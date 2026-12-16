"""Write the MLPerf Endpoints v1.0 disclosure files into finished DeepSeek-R1 run folders.

The client writes only the results. Each run folder also needs (rules §8.1–§8.4;
`endpoints-submission-cli runs create` refuses a folder without the first three):
  point.yaml, system_desc.json, system_power.json,
  src/vllm/                               shared: README, launch scripts, client configs, AITER configs, vLLM patches
  documentation/software_disclosure.md    shared; becomes docs/ in the bundle
server_configs/servers.json (written by run_benchmark.sh) stays as the point's exact server launch.

Almost everything is read from this node, the vLLM image, the run folder (config.yaml,
performance/result_summary.json, server_configs/servers.json) and the checkpoint. The few values no
command can know come from the environment (`source site.env`, see site.env.example): MLPERF_ORG,
MLPERF_SYSTEM_NAME, MLPERF_AVAIL_URL, and MLPERF_CPU_TDP_W / MLPERF_CPU_TDP_SOURCE unless the CPU is in
KNOWN_CPU_TDP.

Everything under src/ and documentation/ is the same for every point (the CLI requires identical copies,
and adding a point must not change them, §8.1). Only point.yaml, system_desc.json (the point's
parallelism) and server_configs/ differ between points.

Each point declares its own server layout (§4.5.3, from its servers.json):
  SERVER=dp8  attention data-parallel x8 + expert parallel x8 = one 8-GPU replica: TP1 PP1 EP8 DP1
  SERVER=tp8  tensor parallel x8: TP8 PP1 EP1 DP1
and its speculative decoding (MTP, the model's native head; approved by checksum in approved_drafters.yaml)
and KV-cache precision.

Usage (on the node that ran the points):
  python3 scripts/write_disclosures.py --show                          # print what would be written
  python3 scripts/write_disclosures.py --c-max 2048 results/conc2048_dp8 results/conc1536_dp8 ...
  python3 scripts/write_disclosures.py --c-max 2048 results/offline_dp8 --offline dedicated
--c-min is the lowest fixed concurrency of the curve (default 32); with --c-max it sets each point's
region (rules §5.5).
"""

import argparse
import datetime
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import yaml

SETUPS = Path(__file__).resolve().parent.parent
DATASET_SIZE = 4388
SEEDS = {"scheduler_rng_seed": 10487924139932647040, "sample_index_rng_seed": 586478644936801402,
         "model_seed": 9315206023656308754}                        # seed set A (endpoints_policies seedset.yaml)
SEED_SET_ID, SEED_SET_PUBLISHED = "A", (2026, 10, 1)               # set A: published for cohort 2026-10-C1
DEFAULT_COHORT = "2026-11-C0"                                       # 4 Nov 2026
IMAGE = "vllm/vllm-openai-rocm:v0.31.0"                             # must match run_benchmark.sh
CLIENT_COMMIT = "8ec2d58"                                           # must match run_benchmark.sh
MODEL_REPO, MODEL_REVISION = "deepseek-ai/DeepSeek-R1", "56d4cbbb4d29f4355bab4b9a39ccb717a14ad5ad"
DRAFTER_CHECKSUM = f"git-sha1:{MODEL_REVISION}"                     # approved_drafters.yaml entry for the MTP head
GEMM_CSV = "a8w8_blockscale_tuned_gemm_dsr1_tp1.csv"                # aiter_configs/, mounted by SERVER=dp8
BPRE_CSV = "a8w8_blockscale_bpreshuffle_tuned_gemm_dsr1_tp1.csv"    # aiter_configs/, mounted by SERVER=dp8
AITER_CFG = "/usr/local/lib/python3.12/dist-packages/aiter/configs/model_configs"
VLLM_PY = "/usr/local/lib/python3.12/dist-packages/vllm"
PATCHES = {   # vllm_patch/ file -> the image file it replaces (SERVER=dp8, read-only mounts)
    "scaled_mm_aiter.py": f"{VLLM_PY}/model_executor/kernels/linear/scaled_mm/aiter.py",
    "fused_moe_layer.py": f"{VLLM_PY}/model_executor/layers/fused_moe/layer.py",
}
TOPO_DEST = "/rccl_topo.xml"                                         # where run_benchmark.sh mounts NCCL_TOPO_FILE
MI300X_TDP = (750, "https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/data-sheets/amd-instinct-mi300x-data-sheet.pdf")
KNOWN_CPU_TDP = {  # default TDP and the vendor page that states it; add yours, or set MLPERF_CPU_TDP_W/_SOURCE
    "AMD EPYC 9534 64-Core Processor": (280, "https://www.amd.com/en/products/processors/server/epyc/4th-generation-9004-and-8004-series/amd-epyc-9534.html"),
}
SHARED_SCRIPTS = ("run_benchmark.sh", "run_pareto.sh", "record_servers.py", "download_model.sh",
                  "write_disclosures.py", "diagnose.sh", "diagnose_report.py", "model_check.py",
                  "fix_rccl_topology.sh", "node_check.sh", "node_check.py")
SHARED_CONFIGS = ("deepseek_r1_perf.yaml", "deepseek_r1_accuracy.yaml")
MAX_NUM_SEQS_DEFAULT = 1024   # vLLM 0.31.0 default for GPUs with >= 160 GiB (engine/arg_utils.py get_batch_defaults)
WARNINGS: list[str] = []


def sh(cmd: str) -> str:
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def need(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value or value.startswith("<"):
        sys.exit(f"Set {name} (see site.env.example), then run again")
    return value


# ---------------------------------------------------------------- cohort (Submission Rules §4.2, §4.6)
def cohort_date(cohort: str) -> datetime.date:
    """Cohort date: the 1st (C0) or 3rd (C1) Wednesday of the month."""
    m = re.fullmatch(r"(\d{4})-(\d{2})-C([01])", cohort)
    if not m:
        sys.exit(f"MLPERF_TARGET_COHORT={cohort!r} is not YYYY-MM-C0 or YYYY-MM-C1")
    year, month, idx = int(m[1]), int(m[2]), int(m[3])
    first = datetime.date(year, month, 1)
    first_wed = first + datetime.timedelta(days=(2 - first.weekday()) % 7)
    return first_wed + datetime.timedelta(weeks=2 * idx)


def check_cohort(cohort: str) -> None:
    """Seed set A is adoptable for its publication cohort and the three after it (§4.6)."""
    date = cohort_date(cohort)
    y, mo, i = SEED_SET_PUBLISHED
    window = []
    for _ in range(4):
        window.append(f"{y:04d}-{mo:02d}-C{i}")
        y, mo, i = (y, mo, 1) if i == 0 else ((y + 1, 1, 0) if mo == 12 else (y, mo + 1, 0))
    if cohort not in window:
        sys.exit(f"Target cohort {cohort} is outside seed set {SEED_SET_ID}'s adoption window ({', '.join(window)})")
    days = (date - datetime.date.today()).days
    if days < 2:
        sys.exit(f"Target cohort {cohort} ({date}) is {'past' if days < 0 else 'too close'}: automated compliance "
                 "must pass at least one business day before the cohort date; set a later MLPERF_TARGET_COHORT")
    if days < 8:
        WARNINGS.append(f"cohort {cohort} is {days} day(s) away; automated compliance can take up to a week "
                        "and must pass at least one business day before the cohort date")


# ---------------------------------------------------------------- the node and the software
def gpu_models_from_rocm(text: str, expected_count: int) -> list[str]:
    cards: dict[int, dict[str, str]] = {}
    for line in text.splitlines():
        match = re.match(r"GPU\[(\d+)\]\s*:\s*([^:]+):\s*(.*?)\s*$", line)
        if match:
            cards.setdefault(int(match[1]), {})[match[2].strip()] = match[3].strip()
    if not expected_count or len(cards) != expected_count:
        return []
    models = set()
    for card in cards.values():
        series = card.get("Card Series", "")
        if "MI300X" in series:
            models.add(series)
        elif (card.get("Card Model", "").lower() == "0x74b5"
              and card.get("Subsystem ID", "").lower() == "0x74a1"
              and card.get("GFX Version") == "gfx942"
              and "[AMD/ATI]" in card.get("Card Vendor", "")):
            models.add("AMD Instinct MI300X")
        else:
            return []
    return sorted(models)


def detect_hardware() -> dict:
    cpu = dict(re.findall(r"^([^:\n]+):\s*(.*)$", sh("lscpu"), re.M))
    mem_kib = int(re.search(r"MemTotal:\s+(\d+)", Path("/proc/meminfo").read_text()).group(1))
    disks = [(n, int(s)) for n, s, t in (ln.split() for ln in sh("lsblk -dbno NAME,SIZE,TYPE").splitlines()) if t == "disk"]
    gpus = sorted({Path(p).read_text().strip() for p in Path("/sys/class/drm").glob("card*/device/product_name")
                   if Path(p).parent.joinpath("vendor").read_text().strip() == "0x1002"})
    vram_out = sh("rocm-smi --showmeminfo vram")
    n_gpu = len(re.findall(r"^GPU\[\d+\].*VRAM Total Memory \(B\)", vram_out, re.M))
    vram = re.search(r"VRAM Total Memory \(B\):\s*(\d+)", vram_out)
    if not gpus:
        gpus = gpu_models_from_rocm(sh("rocm-smi --showproductname"), n_gpu)
        if gpus:
            WARNINGS.append("GPU product_name unavailable in sysfs; identity verified from rocm-smi "
                            "--showproductname (MI300X series or AMD VF 74b5/subsystem 74a1/gfx942)")
    dimms = Counter()
    dmi = "" if os.environ.get("MLPERF_HOST_MEMORY") else sh("dmidecode -t memory 2>/dev/null")
    for dev in dmi.split("\n\n"):
        size = re.search(r"^\s+Size:\s*(\d+ [GT]B)", dev, re.M)
        if not size:
            continue
        kind = re.search(r"^\s+Type:\s*(\S+)", dev, re.M)
        speed = re.search(r"^\s+Configured Memory Speed:\s*(\d+)", dev, re.M)
        part = re.search(r"^\s+Part Number:\s*(\S.*?)\s*$", dev, re.M)
        dimms[f"{size.group(1)} {kind.group(1) if kind else ''}-{speed.group(1) if speed else '?'}"
              f"{' (' + part.group(1) + ')' if part else ''}"] += 1
    memory = os.environ.get("MLPERF_HOST_MEMORY") or ", ".join(f"{n}x {d}" for d, n in dimms.items())
    cards: dict[str, list[str]] = {}        # one entry per NIC card (its PCI functions share bus:device)
    for ln in sh("lspci -mm").splitlines():
        f = shlex.split(ln)
        if len(f) > 3 and f[1] in ("Ethernet controller", "Infiniband controller", "Network controller"):
            cards.setdefault(f[0].rsplit(".", 1)[0], []).append(f"{f[2].split()[0]} {f[3]}")
    models = Counter(f"{v[0]} ({len(v)} port{'s' if len(v) > 1 else ''})" for v in cards.values())
    nics = os.environ.get("MLPERF_NICS") or f"{len(cards)}: " + ", ".join(f"{n}x {m}" for m, n in models.items())
    return {
        "cpu_model": cpu.get("Model name", "?"), "sockets": int(cpu.get("Socket(s)", 1)),
        "cores": int(cpu.get("Core(s) per socket", 0)),
        "mem": f"{mem_kib / 2**30:.1f} TiB" if mem_kib > 2**30 else f"{mem_kib / 2**20:.0f} GiB",
        "dimms": memory, "nics": nics, "disks": disks,
        "gpu_model": gpus[0].replace(" OAM", "") if gpus else "?", "gpu_count": n_gpu,
        "vram": f"{round(int(vram.group(1)) / 2**30)} GB" if vram else "?",
        "os": re.search(r'^PRETTY_NAME="?([^"\n]*)', Path("/etc/os-release").read_text(), re.M).group(1),
        "kernel": os.uname().release,
        "amdgpu": Path("/sys/module/amdgpu/version").read_text().strip()
        if Path("/sys/module/amdgpu/version").exists() else sh("modinfo -F version amdgpu"),
    }


def server_presets() -> dict:
    """Each SERVER configuration's environment, mounts and vLLM arguments, read from run_benchmark.sh."""
    text = (SETUPS / "scripts/run_benchmark.sh").read_text()
    common_env = re.search(r"^env_args=\((.*)\)$", text, re.M).group(1).split()
    spec = re.search(r"^  spec_args=\((.*)\)$", text, re.M).group(1).replace('"$NUM_SPEC_TOKENS"', "1").split()
    presets = {}
    for name in ("dp8", "tp8"):
        block = re.search(rf"^  {name}\)\n(.*?);;", text, re.M | re.S).group(1)
        env = [w for w in re.findall(r"-e (\w+=\S+?)\)?$", block, re.M)]
        part = lambda var: [w.replace('"$KV_CACHE_DTYPE"', "fp8_e4m3").replace('"$A2A"', "mori_high_throughput")
                            for w in re.search(rf"{var}=\((.*?)\)", block, re.S).group(1).split()]
        mounts = re.findall(r"(?:aiter_configs|vllm_patch)/(\S+?):", block)
        presets[name] = {"env": [e for e in common_env if e != "-e"] + env,
                         "args": part("vllm_args") + spec + part("graph_args"), "mounts": mounts}   # run_benchmark.sh's order
    return presets


def arg_value(args: list[str], flag: str) -> str | None:
    for i, a in enumerate(args):
        if a == flag and i + 1 < len(args):
            return args[i + 1]
        if a.startswith(flag + "="):
            return a.split("=", 1)[1]
    return None


def point_layout(run: Path) -> dict:
    """The point's server launch, from server_configs/servers.json (recorded by run_benchmark.sh)."""
    rec = run / "server_configs/servers.json"
    if not rec.exists():
        sys.exit(f"{run}: no server_configs/servers.json. run_benchmark.sh records it from the running server; "
                 "a point without it cannot be described")
    doc = json.loads(rec.read_text())
    servers, opts = doc["servers"], doc.get("options", {})
    if len(servers) != 1:
        sys.exit(f"{rec}: expected one vLLM server, found {len(servers)}")
    s = servers[0]
    args, env = s["args"], sorted(s["env"])
    allowed = {"DeepSeek-R1 -> /model", f"{GEMM_CSV} -> {AITER_CFG}/{GEMM_CSV}", f"{BPRE_CSV} -> {AITER_CFG}/{BPRE_CSV}",
               *(f"{f} -> {dest}" for f, dest in PATCHES.items())}
    link_targets = lambda m: m.split(" -> ")[1].endswith("/" + m.split(" -> ")[0])   # model symlink targets, same path
    topo = [m for m in s.get("mounts", []) if m.endswith(f"-> {TOPO_DEST}")]   # RCCL topology (fix_rccl_topology.sh)
    other = [m for m in s.get("mounts", []) if m not in allowed and m not in topo and not m.endswith("-> /model")
             and not link_targets(m)]
    if other:
        sys.exit(f"{run}: the server mounted {other}. This script discloses only the vLLM image plus this folder's AITER "
                 "configs and vllm_patch/ files; other changes must be disclosed and publicly available too (Submission "
                 "Rules §7.2)")
    if not any(a == "--no-enable-prefix-caching" for a in args):
        sys.exit(f"{run}: prefix caching was on; the client cannot salt pre-tokenized prompts (§6.3.1)")
    tp = int(arg_value(args, "--tensor-parallel-size") or 1)
    dp = int(arg_value(args, "--data-parallel-size") or 1)
    ep = "--enable-expert-parallel" in args
    if tp * dp != 8:
        sys.exit(f"{run}: TP{tp} x DP{dp} does not engage the 8 GPUs (§9.1 maximal engagement)")
    seqs = int(arg_value(args, "--max-num-seqs") or MAX_NUM_SEQS_DEFAULT)
    method = arg_value(args, "--speculative-config.method")
    n_spec = int(arg_value(args, "--speculative-config.num_speculative_tokens") or 0) if method else 0
    if method not in (None, "mtp"):
        sys.exit(f"{run}: speculative decoding method {method!r}; only the native MTP head is approved for DeepSeek-R1")
    if dp > 1 and ep:     # attention DP + expert parallel over the same GPUs: one replica (§4.5.3)
        decl = {"tp": 1, "ep": dp * tp, "dp": 1, "batch": dp * seqs,
                "summary": f"TP1 EP{dp * tp} DP1 (attention data-parallel x{dp} inside one {dp * tp}-GPU replica)",
                "layout": f"one vLLM server, attention data-parallel x{dp} (--data-parallel-size {dp} "
                          f"--tensor-parallel-size {tp}) and expert parallel x{dp * tp} over the same GPUs "
                          f"(--enable-expert-parallel): one {dp * tp}-GPU replica (rules §4.5.3)"}
    elif dp == 1:
        decl = {"tp": tp, "ep": 1, "dp": 1, "batch": seqs, "summary": f"TP{tp} PP1 EP1 DP1",
                "layout": f"one vLLM server, tensor parallel x{tp}"}
    else:
        sys.exit(f"{run}: DP{dp} without expert parallelism is not a layout this script describes")
    return {"args": args, "env": env, "seqs": seqs, "kv": arg_value(args, "--kv-cache-dtype") or "auto",
            "mtp": n_spec, "server": opts.get("SERVER", "?"), "image_digests": doc.get("image_digests", []),
            "rccl_topo": bool(topo), **decl}


def regions(c_min: int, c_max: int) -> dict:
    """Rules §5.5 reference algorithm (with the 10 % High margin)."""
    i = math.log2(c_max - c_min) / 3
    low_end, med_end = round(c_min + 2**i), round(c_min + 2 ** (2 * i))
    return {"low_latency": (1, c_min), "low_concurrency": (c_min + 1, low_end),
            "med_concurrency": (low_end + 1, med_end), "high_concurrency": (med_end + 1, math.ceil(1.1 * c_max))}


def region_of(c: int, c_min: int, c_max: int) -> str:
    for name, (lo, hi) in regions(c_min, c_max).items():
        if lo <= c <= hi:
            return name
    sys.exit(f"concurrency {c} is outside every region for C_min {c_min}, C_max {c_max}")


def steady_state_block(summary: dict, min_s: float) -> dict | None:
    """§4.4 / §8.3 block from the client's steady_state result (none for Offline: the client skips it)."""
    ss = summary.get("steady_state")
    if not ss:
        return None
    state = {"steady": "Plateau", "up": "Drifting Up", "down": "Drifting Down"}
    block = {"window": {"super_pass_size": ss.get("superpass_size")}}
    if ss.get("found"):
        w = ss["window"]
        n_sp, dur = w["sp_hi"] - w["sp_lo"], (w["end_ns"] - w["start_ns"]) / 1e9
        block["window"].update(super_pass_start=w["sp_lo"], super_pass_end=w["sp_hi"] - 1,
                               n_samples=w["n_samples"], duration_s=round(dur, 1))
        block["status"] = ("insufficient_passes" if n_sp < 4 else
                           "insufficient_duration" if dur < min_s else "windowable")
        block["verdict"] = ("anomaly" if (ss.get("anomaly") or {}).get("detected") else
                            "drifting_up" if ss.get("drifting_up") else "STEADY STATE")
        block["state"] = {k: state[v] for k, v in (ss.get("global_trend") or {}).items() if v in state}
    else:
        n_sp, reason = ss.get("n_super_passes") or 0, ss.get("reason") or ""
        block["status"] = ("partial_dataset" if n_sp < 1 else
                           "insufficient_duration" if n_sp > 4 and "too short" in reason else "insufficient_passes")
        block["verdict"], block["reason"] = "not found", reason
    return block


# ---------------------------------------------------------------- shared files (identical for every point)
def short_name() -> str:
    """§8.2: at most 20 characters (MLPERF_SHORT_NAME, else the start of MLPERF_SYSTEM_NAME)."""
    name = os.environ.get("MLPERF_SHORT_NAME", "").strip() or need("MLPERF_SYSTEM_NAME")[:20].rstrip()
    if len(name) > 20:
        sys.exit(f"MLPERF_SHORT_NAME {name!r} is {len(name)} characters; §8.2 allows at most 20")
    return name


def rccl_topology(runs: list[Path]) -> Path | None:
    """The RCCL topology file the runs' servers mounted (NCCL_TOPO_FILE), checked against the sha256 recorded with
    each launch; None when no run used one."""
    shas = set()
    for r in runs:
        doc = json.loads((r / "server_configs/servers.json").read_text()) if (r / "server_configs/servers.json").exists() else {}
        if any(m.endswith(f"-> {TOPO_DEST}") for s in doc.get("servers", []) for m in s.get("mounts", [])):
            sha = (doc.get("options") or {}).get("RCCL_TOPO_SHA256")
            if not sha:
                sys.exit(f"{r}: the server used an RCCL topology file but its sha256 is not recorded; rerun the point "
                         "with the current scripts/run_benchmark.sh")
            shas.add(sha)
    if not shas:
        return None
    if len(shas) > 1:
        sys.exit(f"The runs used {len(shas)} different RCCL topology files; one submission discloses one")
    path = Path(os.environ.get("NCCL_TOPO_FILE") or SETUPS / "rccl_topo.xml")
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() not in shas:
        sys.exit(f"The runs used an RCCL topology file with sha256 {shas.pop()}; set NCCL_TOPO_FILE to that file "
                 f"({path} is missing or differs)")
    return path


def cpu_power_source(hw: dict) -> dict:
    source_type = os.environ.get("MLPERF_CPU_TDP_SOURCE_TYPE", "vendor_spec")
    if source_type == "mlc_default":
        if not re.search(r"\b(intel|xeon|amd|epyc)\b", hw["cpu_model"], re.I) or hw["cores"] <= 0:
            sys.exit("MLCommons D.2 CPU default requires a known x86 CPU and a positive core count")
        return {"value_w": 350 if hw["cores"] <= 64 else 500,
                "source_type": "mlc_default", "source": "D.2"}
    if source_type not in {"vendor_spec", "publication", "public_statement"}:
        sys.exit(f"Invalid MLPERF_CPU_TDP_SOURCE_TYPE={source_type!r}")
    tdp = KNOWN_CPU_TDP.get(hw["cpu_model"])
    if os.environ.get("MLPERF_CPU_TDP_W"):
        tdp = (int(need("MLPERF_CPU_TDP_W")), need("MLPERF_CPU_TDP_SOURCE"))
    if not tdp:
        sys.exit(f"Unknown CPU '{hw['cpu_model']}': provide a verifiable public TDP source "
                 "or select MLPERF_CPU_TDP_SOURCE_TYPE=mlc_default")
    return {"value_w": tdp[0], "source_type": source_type, "source": tdp[1]}


def runtime_disclosure(cfg: dict, dedicated: bool, concurrency: int) -> dict:
    settings = cfg.get("settings", {})
    runtime = settings.get("runtime", {})
    return {
        "load_pattern": "max_throughput" if dedicated else "concurrency",
        "min_duration_ms": runtime.get("min_issue_duration_ms") or 0,
        "required_min_duration_ms": None if dedicated else (600000 if concurrency <= 32 else 1200000),
        "duration_config_field": "settings.runtime.min_issue_duration_ms",
        "duration_note": ("Configured issue-duration floor, not a steady-state-window guarantee. "
                          "0 means no issue-duration floor was configured; the required minimum is "
                          "a rules threshold, not an executed setting."),
        "n_samples_to_issue": runtime.get("n_samples_to_issue"),
        "min_sample_count": DATASET_SIZE,
        "stream_all_chunks": bool((settings.get("client") or {}).get("stream_all_chunks")),
        "runtime": SEEDS,
    }


def shared_files(model_host: Path, client_sha: str, hw: dict, rccl_topo: Path | None = None) -> dict:
    """System-level descriptor parts, system_power.json and the src/ + documentation/ contents."""
    cpu_power = cpu_power_source(hw)
    if hw["gpu_count"] != 8 or "MI300X" not in hw["gpu_model"]:
        sys.exit(f"Expected 8x AMD Instinct MI300X, found {hw['gpu_count']}x {hw['gpu_model']}")
    if not hw["dimms"]:
        sys.exit("DIMM information is unavailable: set MLPERF_HOST_MEMORY, e.g. "
                 "'24x 96 GB DDR5-4800 RDIMM (part number), 1 per channel'")
    avail = need("MLPERF_AVAIL_URL")
    if not avail.startswith(("https://", "http://")):
        sys.exit("MLPERF_AVAIL_URL must be a URL")
    cooling = os.environ.get("MLPERF_COOLING", "air")
    vllm = (sh(f"docker run --rm --network none --entrypoint python3 {IMAGE} -c 'import vllm; print(vllm.__version__)' 2>/dev/null").splitlines() or ["?"])[-1]
    rocm = sh(f"docker run --rm --network none --entrypoint cat {IMAGE} /opt/rocm/.info/version") or "?"
    digest = sh(f"docker image inspect --format '{{{{index .RepoDigests 0}}}}' {IMAGE}") or IMAGE
    attribution = ("Benchmark recipe and performance-tuning guidance provided by MangoBoost; "
                   f"serving runtime: vLLM {vllm} with ROCm/AITER.")
    presets = server_presets()
    node = {
        "system_node_ensemble_id": 0, "number_of_nodes": 1,
        "host_processor_model_name": hw["cpu_model"], "host_processors_per_node": hw["sockets"],
        "host_processor_core_count": hw["cores"], "host_memory_capacity": hw["mem"],
        "host_memory_configuration": hw["dimms"],
        "accelerator_info": [{
            "accelerator_model_name": hw["gpu_model"], "accelerators_per_node": hw["gpu_count"],
            "accelerator_memory_capacity": hw["vram"], "accelerator_memory_type": "HBM3",
            "accelerator_interconnect": "AMD Infinity Fabric, fully connected 8-GPU mesh",
            "accelerator_host_interconnect": "PCIe Gen5 x16",
        }],
        "host_network_card_count": hw["nics"], "host_networking": "Ethernet (client runs on the same node)",
        "host_storage_capacity": f"{sum(s for _, s in hw['disks']) / 1e12:.1f} TB in {len(hw['disks'])} drives",
        "host_storage_type": "NVMe SSD" if any(n.startswith("nvme") for n, _ in hw["disks"]) else "SSD",
        "cooling": f"{cooling}-cooled", "inference_backend": f"ROCm {rocm} (in the vLLM image)",
        "driver": f"amdgpu {hw['amdgpu']}", "operating_system": f"{hw['os']} (kernel {hw['kernel']})",
        "filesystem": sh(f"findmnt -no FSTYPE -T {shlex.quote(str(model_host))}") or "?", "container_link": digest,
        "sw_notes": attribution,
    }
    system = {
        "submitter_org_names": need("MLPERF_ORG"),
        "system_name": need("MLPERF_SYSTEM_NAME"),
        "shortened_system_name": short_name(),
        "division": "Standardized",
        "system_availability_status": os.environ.get("MLPERF_AVAIL_STATUS", "Available"),
        "availability_url": avail, "system_size": "8 accelerators",
        "system_node_ensemble_count": 1, "system_node_ensemble_total": 1,
        "serving_framework": f"vLLM {vllm} (image {digest})", "node_types": [node], "disaggregated": False,
        # The checker requires every field but the parallelism ones to be the same at every point
        # (system-description-consistency), so these two describe both layouts; each point's own layout is in
        # its config_summary / config_summary_notes and server_configs/servers.json.
        "endpoint_url": "http://localhost:8000/v1/completions (one vLLM server per point; client on the same node)",
        "node_config": "1 node, 8x AMD Instinct MI300X, one vLLM server on all 8 GPUs per point, started by "
                       "run_benchmark.sh: either attention data-parallel x8 + expert parallel x8 (SERVER=dp8) or "
                       "tensor parallel x8 (SERVER=tp8); see config_summary",
    }
    power = {
        "system_desc_id": system["system_name"], "cooling": cooling,
        "node_sets": [{
            "node_set_id": 0, "system_node_ensemble_id": 0, "nodes_provisioned": 1, "power_method": "component_sum",
            "components": {
                "cpu": {"model": hw["cpu_model"], "count_per_node": hw["sockets"],
                        "tdp_per_unit": cpu_power},
                "accelerator": {"model": "AMD Instinct MI300X", "count_per_node": 8,
                                "tdp_per_unit": {"value_w": MI300X_TDP[0], "source_type": "vendor_spec",
                                                 "source": MI300X_TDP[1]}},
                "scale_up_network": {"method": "none"}}}],
        "scale_out": {"present": False},
    }
    fmt = lambda p: (" ".join(f"`{e}`" for e in p["env"]),
                     " ".join(p["args"]) + " --trust-remote-code --no-enable-prefix-caching")
    dp8_env, dp8_args = fmt(presets["dp8"])
    tp8_env, tp8_args = fmt(presets["tp8"])
    readme = f"""# DeepSeek-R1 benchmark on 8x AMD Instinct MI300X

{attribution}

## 1. Set up the environment

Run all commands from the benchmark implementation directory: the folder containing
`scripts/run_benchmark.sh`, `deepseek_r1_accuracy.yaml`, `deepseek_r1_perf.yaml`,
`aiter_configs/` and `vllm_patch/`. All command paths below are relative to that folder;
its location within the submission repository does not matter.

Use a separate working copy for new measurements if existing results must be preserved:
`scripts/run_benchmark.sh` overwrites the result folder for a point. Client and server run on the same node.

Requirements: Linux, 8 idle MI300X GPUs and a working ROCm host driver, Docker usable by this user,
`rocm-smi`, git, curl, Python 3 with PyYAML, `uv` and `uvx` on PATH, internet access, and about
720 GB for the checkpoint plus about 25 GB for results on local storage. The client/evaluator
Python dependencies are installed by the benchmark script with `uv sync --frozen`.

The measured Azure node used {hw["os"]} / kernel {hw["kernel"]},
amdgpu {hw["amdgpu"]}, and {hw["sockets"]}x {hw["cpu_model"]}. The software image contains
vLLM {vllm} and ROCm {rocm}; the host must already have a compatible GPU driver.

```bash
chmod +x scripts/*.sh
export DATA_DIR=/mnt/resource_nvme
export MODEL_HOST="$DATA_DIR/DeepSeek-R1"
unset ENDPOINTS_DIR CONCURRENCY SERVER ACCURACY DRY_RUN KEEP_SERVER TAG_SUFFIX PROFILE_DIR
unset KV_CACHE_DTYPE NUM_SPEC_TOKENS N_SAMPLES A2A LCB_IMAGE NCCL_TOPO_FILE NCCL_DEBUG NCCL_DEBUG_SUBSYS
unset VLLM_ROCM_USE_AITER_MOE
export N_SAMPLES=4388 KV_CACHE_DTYPE=fp8_e4m3 NUM_SPEC_TOKENS=1 KEEP_SERVER=0
export A2A=mori_high_throughput
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
```

Change only `DATA_DIR`/`MODEL_HOST` if your local storage differs. Keep the same environment in
one shell for the remaining steps. Do not source an older benchmark environment after these exports.

## 2. Download the image and model

Pull the image by digest and tag it with the name used by the benchmark script:

```bash
docker pull {digest}
docker tag {digest} {IMAGE}
./scripts/download_model.sh
```

The model is `{MODEL_REPO}` at revision `{MODEL_REVISION}` (published FP8 weights, served as is).
The download helper downloads or repairs the checkpoint and writes the record required by the
benchmark into `$DATA_DIR/model_verified.txt`.
The checkpoint is downloaded by this step; the verification record is generated locally.
The public checkpoint and tokenizer do not require a Hugging Face token.

""" + ("""## 3. Select the topology

On the measured Azure node, use the bundled corrected topology:

```bash
export NCCL_TOPO_FILE="$PWD/rccl_topo.xml"
```

On **another node**, do not assume that Azure's topology is valid. If the checkout already contains
Azure's file, preserve it under a different name first; the helper does not remove a pre-existing
output when it decides that no fix is needed:

```bash
unset NCCL_TOPO_FILE
if [[ -f rccl_topo.xml ]]; then
  mv rccl_topo.xml rccl_topo.azure.xml
fi
./scripts/fix_rccl_topology.sh
if [[ -f rccl_topo.xml ]]; then
  export NCCL_TOPO_FILE="$PWD/rccl_topo.xml"
fi
```

`rccl_topo.xml` is included with the benchmark source. `rccl_topo.azure.xml` is the backup created
by the command above, not an additional input file.

This helper uses all eight idle GPUs. If it reports that no topology file is needed, leave
`NCCL_TOPO_FILE` unset. If it fails, stop and investigate instead of using the Azure file as a fallback.

""" if rccl_topo else "") + f"""## 4. Run the benchmarks

The script pins the unmodified MLPerf Endpoints client to `{client_sha}` and fetches its 4,388-prompt
dataset from the pinned revision when absent. On a fresh `DATA_DIR`, evaluator setup occurs once.
The benchmark client, dataset and evaluator are downloaded by the script; they are not bundled
with the benchmark source. The container images are also downloaded when needed.
The YAML templates use 24 client workers.

Run the commands below **one at a time**.
Before each command, check `docker ps` and `rocm-smi --showmemuse --showpids`: all eight GPUs must
be idle, with no workload PIDs and at most 5% VRAM allocated. After a server is removed, wait until
VRAM is released before starting the next point. A busy-GPU exit stops that point; it is not queued.
Do not delete somebody else's containers. Confirm each command succeeded before continuing.

```bash
ACCURACY=1 SERVER=dp8 CONCURRENCY= ./scripts/run_benchmark.sh
ACCURACY=1 SERVER=dp8 CONCURRENCY=2048 ./scripts/run_benchmark.sh
ACCURACY=0 SERVER=dp8 CONCURRENCY=1536 ./scripts/run_benchmark.sh
ACCURACY=0 SERVER=dp8 CONCURRENCY=1024 ./scripts/run_benchmark.sh
ACCURACY=0 SERVER=dp8 CONCURRENCY=512 ./scripts/run_benchmark.sh
ACCURACY=1 SERVER=dp8 CONCURRENCY=192 ./scripts/run_benchmark.sh
ACCURACY=1 SERVER=tp8 CONCURRENCY=45 ./scripts/run_benchmark.sh
ACCURACY=1 SERVER=tp8 CONCURRENCY=32 ./scripts/run_benchmark.sh
```

Empty `CONCURRENCY` means dedicated Offline. Accuracy points use `--mode both`: performance first,
then accuracy on the same server at the same concurrency. The other three points use performance
mode only. `scripts/run_pareto.sh` runs these same eight mixed-layout points in sequence,
reusing the server only while its launch configuration matches.
Keep FP8 KV at all eight points; a BF16 retry is a different configuration, not the submitted result.

Each command writes `results/offline_dp8/` or `results/conc<C>_<SERVER>/`, plus logs in `logs/`.
These output directories are created during the run, not required as source inputs.
The final Key metrics section reports throughput, request counts and accuracy where enabled.
The exact-match accuracy threshold is 80.5446. The script prints an accuracy failure but does not
make that score failure a nonzero shell exit. Low-concurrency points take hours, with accuracy
adding a second pass.
"""
    software = f"""# Software disclosure: DeepSeek-R1 on 8x AMD Instinct MI300X

| Component | Version |
|---|---|
| Serving framework | {system["serving_framework"]}. `SERVER=dp8` mounts two vLLM source patches over the image's files (`src/vllm/vllm_patch/`, see below); `SERVER=tp8` runs the image unpatched |
| Benchmark recipe and tuning guidance | {attribution} |
| Accelerator software | {node["inference_backend"]} |
| GPU driver | {node["driver"]} |
| Operating system | {node["operating_system"]} |
| Power accounting | {"MLC Estimated Power; CPU default from Appendix D.2" if cpu_power["source_type"] == "mlc_default" else "Component-sum power; CPU from the disclosed public source"}. CPU {cpu_power["value_w"]} W/socket; MI300X 750 W/GPU from AMD specification. Not measured wall power |
| Benchmark client | mlcommons/endpoints at commit {client_sha}, unmodified |
| Client workers | 24, as recorded in every submitted `config.yaml`. Packaged templates explicitly pin this measured value; the measurement-time templates resolved it automatically on the Azure node |
| Model | {MODEL_REPO} at revision {MODEL_REVISION}, as published (FP8 e4m3 block-scaled weights); no weight transformation |
| Server layouts (per point, see its `system_desc.json`) | `SERVER=dp8`: attention data-parallel x8 + expert parallel x8 on the 8 GPUs, one 8-GPU replica (TP1 EP8 DP1). `SERVER=tp8`: tensor parallel x8 (TP8 EP1 DP1) |
| vLLM serve arguments, `SERVER=dp8` | `/model --served-model-name {MODEL_REPO} --port 8000 {dp8_args}` |
| Server environment, `SERVER=dp8` | {dp8_env}; `src/vllm/aiter_configs/{GEMM_CSV}` and `{BPRE_CSV}` mounted into AITER's `model_configs/`, and the `src/vllm/vllm_patch/` files over the image's vLLM files |
| vLLM serve arguments, `SERVER=tp8` | `/model --served-model-name {MODEL_REPO} --port 8000 {tp8_args}` |
| Server environment, `SERVER=tp8` | {tp8_env} |
| AITER GEMM configs (`SERVER=dp8`) | `src/vllm/aiter_configs/{GEMM_CSV}`: AITER kernel choices for DeepSeek-R1's FP8 block-scale GEMM shapes at TP1, tuned on MI300X by timing each candidate kernel per shape and batch size (timings in the `us` column). `src/vllm/aiter_configs/{BPRE_CSV}`: the same for AITER's pre-shuffled-weight kernel, used for o_proj (7168 x 16384). Kernel selection only; no data from the benchmark dataset |
| vLLM source patches (`SERVER=dp8`) | `src/vllm/vllm_patch/scaled_mm_aiter.py` (replaces `vllm/model_executor/kernels/linear/scaled_mm/aiter.py`): the weight shapes listed in `DSR1_BPRESHUFFLE_SHAPES` (o_proj, 7168 x 16384) are re-ordered once, at load time, into AITER's pre-shuffled layout and multiplied with AITER's pre-shuffled block-scale GEMM; the same weights and the same product, in another memory layout. `src/vllm/vllm_patch/fused_moe_layer.py` (replaces `vllm/model_executor/layers/fused_moe/layer.py`): with `DSR1_MOE_SKIP_PADDING=1` the MoE skips the padding rows that the data-parallel ranks add to run the same batch size (vLLM's existing padding skip, which it applies only with DeepEP); real tokens are computed as before. Each file's `.diff` shows the change against the image's file |
| KV cache | per point (`point.yaml` kv_cache): FP8 e4m3 (fnuz on gfx942) with unit scales, no calibration, unless the point declares otherwise; prefix caching off |
| Speculative decoding | per point (`point.yaml` speculative_decoding): MTP with the model's native MTP head ({DRAFTER_CHECKSUM}), greedy verification |
| Batch limit | max_num_seqs {MAX_NUM_SEQS_DEFAULT} per engine (vLLM 0.31.0 default for GPUs with >= 160 GiB) |
""" + ("""| RCCL topology (`NCCL_TOPO_FILE`) | `src/vllm/rccl_topo.xml`, mounted at `/rccl_topo.xml`: the topology RCCL detected on this node (`scripts/fix_rccl_topology.sh`), with each GPU pair's XGMI link count set to 1. This node reports more than one link per GPU pair, so RCCL overrates the links and plans too few channels; the file only sets each count to 1, as RCCL reads it on bare-metal MI300X |
""" if rccl_topo else "")
    return {"system": system, "power": power, "readme": readme, "software": software, "rccl_topo": rccl_topo}


def write_shared(run: Path, files: dict) -> None:
    src = run / "src/vllm"
    if src.exists():
        shutil.rmtree(src)
    (src / "scripts").mkdir(parents=True)
    (src / "aiter_configs").mkdir()
    (src / "README.md").write_text(files["readme"])
    for f in SHARED_SCRIPTS:
        shutil.copy2(SETUPS / "scripts" / f, src / "scripts" / f)
    for f in SHARED_CONFIGS:
        shutil.copyfile(SETUPS / f, src / f)
    shutil.copyfile(SETUPS / "site.env.example", src / "site.env.example")
    for f in sorted((SETUPS / "aiter_configs").glob("*.csv")):
        shutil.copyfile(f, src / "aiter_configs" / f.name)
    (src / "vllm_patch").mkdir()
    for f in sorted((SETUPS / "vllm_patch").glob("*")):
        if f.is_file():
            shutil.copyfile(f, src / "vllm_patch" / f.name)
    if files.get("rccl_topo"):
        shutil.copyfile(files["rccl_topo"], src / "rccl_topo.xml")
    (run / "documentation").mkdir(exist_ok=True)
    (run / "documentation/software_disclosure.md").write_text(files["software"])
    (run / "system_power.json").write_text(json.dumps(files["power"], indent=2) + "\n")


# ---------------------------------------------------------------- per point
def write_point(run: Path, files: dict, c_min: int, c_max: int, offline: str, cohort: str) -> None:
    summary = json.loads((run / "performance/result_summary.json").read_text())
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    settings, runtime = cfg.get("settings", {}), cfg.get("settings", {}).get("runtime", {})
    issued = summary.get("n_samples_issued") or 0
    if issued % DATASET_SIZE or issued == 0:
        sys.exit(f"{run}: {issued} samples is not a whole number of passes over {DATASET_SIZE} (rules §6.4)")
    if summary.get("n_samples_completed") != issued or summary.get("n_samples_failed"):
        sys.exit(f"{run}: {summary.get('n_samples_completed')} of {issued} requests completed "
                 f"({summary.get('n_samples_failed')} failed); rerun the point")
    if (runtime.get("scheduler_random_seed"), runtime.get("dataloader_random_seed")) != \
            (SEEDS["scheduler_rng_seed"], SEEDS["sample_index_rng_seed"]):
        sys.exit(f"{run}: the run did not use seed set {SEED_SET_ID}")
    if (settings.get("warmup") or {}).get("enabled"):
        sys.exit(f"{run}: client warmup was on; §6.3.1 forbids unsalted performance prompts")
    pattern = str((settings.get("load_pattern") or {}).get("type", ""))
    dedicated = offline == "dedicated"
    if dedicated != (pattern == "max_throughput"):
        sys.exit(f"{run}: load pattern {pattern!r}; --offline dedicated is for the max_throughput (Offline) run only")
    conc = DATASET_SIZE if dedicated else int(settings["load_pattern"]["target_concurrency"])
    if offline == "elected" and conc != c_max:
        sys.exit(f"{run}: only the C_max point ({c_max}) can be elected as the Offline result (§5.7.2)")
    if not dedicated and (cfg.get("model_params") or {}).get("streaming") != "on":
        sys.exit(f"{run}: fixed-concurrency points must stream (§6.5)")
    acc = run / "accuracy/accuracy_results.json"
    if acc.exists():
        for e in json.loads(acc.read_text()).get("accuracy_scores", []):
            counts = e.get("response_counts") or {}
            if e.get("dataset_type") == "accuracy" and (not e.get("complete") or counts.get("empty") or counts.get("missing")):
                sys.exit(f"{run}: the accuracy run is incomplete ({counts}); rerun the point")
    lay = point_layout(run)
    region = "submitters_choice" if dedicated else region_of(conc, c_min, c_max)
    min_ms = 600000 if conc <= 32 else 1200000
    kv_fp8 = lay["kv"].startswith("fp8")
    kv_text = ("FP8 E4M3 (fnuz on gfx942) with unit scales" if kv_fp8 else f"{lay['kv']} (the model's BF16)")
    point = {
        "concurrency": conc, "region": region, "dataset": "legacy_mlperf_deepseek_r1",
        "dataset_name": "MLPerf DeepSeek-R1 set (4,388 prompts from AIME, MATH500, GPQA, MMLU-Pro, LiveCodeBench)",
        "dataset_type": ("Accuracy + Performance" if any(
            item.get("type") == "accuracy" for item in cfg.get("datasets", [])) else "Performance"),
        "dataset_link": "https://inference.mlcommons-storage.org/metadata/deepseek-r1-datasets-fp8-eval.uri",
        "division": "Standardized", "max_supported_concurrency": c_max, "model_name": "deepseek-r1",
        "model_precision": "FP8", "link_to_model": f"https://huggingface.co/{MODEL_REPO}",
        "model_notes": (f"Canonical {MODEL_REPO} checkpoint as published (block-scaled FP8 e4m3, HF revision "
                        f"{MODEL_REVISION[:8]}), no weight transformation. KV cache {kv_text}. "
                        + (f"The native MTP head is used for speculative decoding ({lay['mtp']} speculative token(s))."
                           if lay["mtp"] else "No speculative decoding at this point.")),
        "seed_set": SEED_SET_ID, "target_cohort": cohort,
        "shared_src": "src/vllm", "shared_docs": "docs",
        "runtime_settings": runtime_disclosure(cfg, dedicated, conc),
        "warmup": {"duration_s": 0, "requests_issued": 0, "requests_completed": 0,
                   "data_source": "none; warmup disabled", "concurrency": 0,
                   "initialization_steps": ["vLLM server started (CUDA graphs captured) and answered /v1/models, an "
                                            "`inference-endpoint probe` and a greedy smoke request before the run"]},
        "kv_cache": ({"dtype": "fp8_e4m3 (fnuz on gfx942)", "scales": "unit (1.0), data-independent", "calibration": "none"}
                     if kv_fp8 else {"dtype": lay["kv"], "scales": "n/a", "calibration": "none"}),
        "speculative_decoding": {
            "method": "mtp", "enabled": bool(lay["mtp"]),
            "drafter": f"native MTP head of {MODEL_REPO} (model.layers.61)",
            "model_id": MODEL_REPO, "weight_checksum": DRAFTER_CHECKSUM,
            "precision": "FP8 block-scaled, as shipped", "release_date": "2025-01-20",
            "link": f"https://huggingface.co/{MODEL_REPO}",
            "tokenizer": "the target model's tokenizer (native head)", "num_speculative_tokens": lay["mtp"],
            "verification": "greedy (temperature 0): every emitted token is the target model's argmax"},
    }
    if offline != "none":
        point["offline"] = offline
    block = steady_state_block(summary, min_ms / 1000)
    if block:
        point["steady_state"] = block
    desc = {
        **files["system"],
        "max_supported_concurrency": c_max,
        "tensor_parallel": lay["tp"], "pipeline_parallel": 1, "expert_parallel": lay["ep"], "data_parallel": lay["dp"],
        "batch": lay["batch"], "config_summary": lay["summary"],
        "config_summary_notes": f"This point (SERVER={lay['server']}): {lay['layout']}, on http://localhost:8000. "
                                f"KV cache {kv_text}; "
                                + (f"MTP speculative decoding, {lay['mtp']} token(s); " if lay["mtp"] else "")
                                + f"max_num_seqs {lay['seqs']} per engine; prefix caching off. Server environment: "
                                f"{', '.join(lay['env'])}. Exact launch: server_configs/servers.json.",
    }
    (run / "point.yaml").write_text(yaml.safe_dump(point, sort_keys=False, width=120))
    (run / "system_desc.json").write_text(json.dumps(desc, indent=2) + "\n")
    write_shared(run, files)
    print(f"{run}: concurrency {conc}, region {region}, offline {offline}, {lay['summary']}, KV {lay['kv']}, "
          f"MTP {lay['mtp']}, steady state {(block or {}).get('status', 'n/a (Offline)')}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", type=Path)
    ap.add_argument("--c-max", type=int)
    ap.add_argument("--c-min", type=int, default=32)
    ap.add_argument("--offline", choices=["none", "elected", "dedicated"], default="none")
    ap.add_argument("--show", action="store_true", help="print system_desc (shared part) and system_power.json; write nothing")
    a = ap.parse_args()
    cohort = os.environ.get("MLPERF_TARGET_COHORT", DEFAULT_COHORT)
    check_cohort(cohort)
    runs = [r.resolve() for r in a.runs]
    for r in runs:
        for f in ("config.yaml", "performance/result_summary.json"):
            if not (r / f).exists():
                sys.exit(f"{r}: no {f}; not a finished run_benchmark.sh run folder")
    # The checkpoint and client come from the runs (all must agree), else from the environment.
    hosts = {yaml.safe_load((r / "config.yaml").read_text())["model_params"]["tokenizer_name"] for r in runs}
    shas = {json.loads((r / "performance/result_summary.json").read_text()).get("git_sha") for r in runs}
    if len(hosts) > 1 or len(shas) > 1:
        sys.exit(f"The runs disagree on the checkpoint {sorted(hosts)} or client commit {sorted(map(str, shas))}")
    model_host = Path(os.environ.get("MODEL_HOST") or (hosts.pop() if hosts else
                      str(Path(os.environ.get("DATA_DIR", SETUPS / "data")) / "DeepSeek-R1")))
    if not (model_host / "config.json").exists():
        sys.exit(f"No checkpoint at {model_host}: set MODEL_HOST")
    record = Path(os.environ.get("DATA_DIR", SETUPS / "data")) / "model_verified.txt"
    if f"{model_host.resolve()} {MODEL_REPO} {MODEL_REVISION}" not in (record.read_text().splitlines() if record.exists() else []):
        WARNINGS.append(f"{model_host} is not recorded as verified in {record}: run scripts/download_model.sh with this "
                        "MODEL_HOST (and DATA_DIR) to check the copy")
    client_sha = (shas.pop() if shas else None) or CLIENT_COMMIT
    if not str(client_sha).startswith(CLIENT_COMMIT):
        sys.exit(f"The runs used client commit {client_sha}, not {CLIENT_COMMIT}")
    files = shared_files(model_host, client_sha, detect_hardware(), rccl_topology(runs))
    if a.show:
        print(json.dumps(files["system"], indent=2), json.dumps(files["power"], indent=2), files["software"], sep="\n")
    else:
        if not runs or not a.c_max:
            sys.exit("Give --c-max and at least one run folder (or --show)")
        if a.offline != "none" and len(runs) != 1:
            sys.exit("--offline applies to one run folder at a time")
        for r in runs:
            write_point(r, files, a.c_min, a.c_max, a.offline, cohort)
    print(f"target cohort {cohort} ({cohort_date(cohort)}), seed set {SEED_SET_ID}")
    for w in WARNINGS:
        print("WARNING:", w)


if __name__ == "__main__":
    main()
