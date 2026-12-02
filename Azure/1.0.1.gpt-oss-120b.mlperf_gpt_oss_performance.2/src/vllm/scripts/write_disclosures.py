"""Write the MLPerf Endpoints v1.0 disclosure files into finished gpt-oss-120b run folders.

The client writes only the results. Each run folder also needs (rules §8.1–§8.4;
`endpoints-submission-cli runs create` refuses a folder without the first three):
  point.yaml, system_desc.json, system_power.json,
  src/vllm/                               shared: README, launch/quantization scripts, client configs
  documentation/software_disclosure.md    shared; becomes docs/ in the bundle
  documentation/calibration.adoc          shared; the weights are post-training quantized (§3.3)
server_configs/servers.json (written by run_benchmark.sh) stays as the point's exact server launch. A run
made before run_benchmark.sh recorded it gets server_configs/servers_from_logs.json instead: each server's
arguments and MoE config as vLLM logged them at start-up, taken from the run's server logs in logs/
(--logs-dir), which are copied to server_configs/logs/.

Almost everything is read from this node, the vLLM image, the run folder (config.yaml,
performance/result_summary.json, server_configs/servers.json) and the checkpoint's config.json.
The few values no command can know come from the environment (`source site.env`, see
site.env.example): MLPERF_ORG, MLPERF_SYSTEM_NAME, MLPERF_AVAIL_URL, and MLPERF_CPU_TDP_W /
MLPERF_CPU_TDP_SOURCE unless the CPU is in KNOWN_CPU_TDP.

Everything under src/ and documentation/ is the same for every point (the CLI requires identical
copies, and adding a point must not change them, §8.1). Only point.yaml, system_desc.json (the
point's parallelism) and server_configs/ differ between points.

Usage (on the node that ran the points):
  python3 scripts/write_disclosures.py --show                         # print what would be written
  python3 scripts/write_disclosures.py --c-max 4096 results/conc32_1x_tp8 results/conc48_8x_tp1 ...
  python3 scripts/write_disclosures.py --c-max 4096 results/offline_8x_tp1 --offline dedicated
--c-min is the lowest fixed concurrency of the curve (default 32); with --c-max it sets each
point's region (rules §5.5).
"""

import argparse
import ast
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
DATASET_SIZE = 6396
SEEDS = {"scheduler_rng_seed": 10487924139932647040, "sample_index_rng_seed": 586478644936801402,
         "model_seed": 9315206023656308754}                        # seed set A (endpoints_policies seedset.yaml)
SEED_SET_ID, SEED_SET_PUBLISHED = "A", (2026, 10, 1)               # set A: published for cohort 2026-10-C1
DEFAULT_COHORT = "2026-11-C0"                                       # 4 Nov 2026
IMAGE = "vllm/vllm-openai-rocm:v0.31.0"                             # must match run_benchmark.sh
CALIB_MD5 = "3455fea2a2afceb69bdabace1ea90714"                      # MLPerf calibration_unique_sampled1024.parquet
MI300X_TDP = (750, "https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/data-sheets/amd-instinct-mi300x-data-sheet.pdf")
KNOWN_CPU_TDP = {  # default TDP and the vendor page that states it; add yours, or set MLPERF_CPU_TDP_W/_SOURCE
    "AMD EPYC 9534 64-Core Processor": (280, "https://www.amd.com/en/products/processors/server/epyc/4th-generation-9004-and-8004-series/amd-epyc-9534.html"),
}
SHARED_SCRIPTS = ("run_benchmark.sh", "run_pareto.sh", "pd_proxy.py", "record_servers.py", "write_disclosures.py",
                  "check_bundle.py", "quantize_fp8.sh", "patch_quark_mlperf_calib.py", "mlc_download.sh",
                  "tune_moe_triton.sh")                             # every script SETUP_README.md refers to
SHARED_CONFIGS = ("gpt_oss_120b_perf.yaml", "gpt_oss_120b_accuracy.yaml")
RUN_TAG_RE = re.compile(r"^(?:offline|conc(\d+))_(\d+)x_tp(\d+)$")  # run_benchmark.sh's results/<RUN_TAG>, default options
LOGS_DIR = SETUPS / "logs"                                          # run_benchmark.sh's LOG_DIR (--logs-dir)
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
    date = cohort_date(cohort)                       # also checks the YYYY-MM-C0/C1 format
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
    dimms = Counter()                       # DIMM layout needs root; "24x 96 GB DDR5-4800 (part)" style
    for dev in sh("sudo -n dmidecode -t memory 2>/dev/null").split("\n\n"):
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
        "server": f"{sh('cat /sys/class/dmi/id/sys_vendor')} {sh('cat /sys/class/dmi/id/product_name')}".strip(),
        "os": re.search(r'^PRETTY_NAME="?([^"\n]*)', Path("/etc/os-release").read_text(), re.M).group(1),
        "kernel": os.uname().release,
        "amdgpu": Path("/sys/module/amdgpu/version").read_text().strip()
        if Path("/sys/module/amdgpu/version").exists() else sh("modinfo -F version amdgpu"),
    }


def static_settings() -> tuple[list[str], list[str]]:
    """The fixed `-e` settings and vLLM flags in run_benchmark.sh's `docker run` (default options).

    Values that change per server or point (GPUs, port, TP) are shown as placeholders; flags that
    only an option adds (EP, speculative decoding, P/D, ...) are left out.
    """
    text = (SETUPS / "scripts/run_benchmark.sh").read_text()
    block = text[text.index('docker run -d --name "${CONTAINER_PREFIX}$i"'):]
    block = block[:block.index('--port "$port"')]
    env = [e for e in re.findall(r"^\s+-e (\w+=[^\s\\]+)", block, re.M) if "$" not in e]
    flags = []
    for line in block.split('"$IMAGE"', 1)[1].splitlines():
        line = line.strip().rstrip("\\").strip()
        # `$([[ "$OPT" == 1 ]] || echo --flag)` passes --flag by default (OPT=0); `&& echo` only when set.
        default_on = re.fullmatch(r'\$\(\[\[ "\$\w+" == 1 \]\] \|\| echo (--[\w-]+)\)', line)
        if default_on:
            flags.append(default_on.group(1))
            continue
        if not line.startswith("--"):
            continue
        line = (line.replace('"$MODEL"', "/models/<checkpoint>").replace('"$SERVED_NAME"', "openai/gpt-oss-120b")
                .replace('"${SRV_TP[$i]}"', "<TP of the point>").replace('"$DP"', "1"))
        if "$" not in line:
            flags.append(line)
    return env, flags


def arg_value(args: list[str], flag: str) -> str | None:
    return args[args.index(flag) + 1] if flag in args and args.index(flag) + 1 < len(args) else None


def server_logs(run: Path) -> dict | None:
    """The vLLM logs of the servers that ran this point: logs/vllm_server_<run folder>_<TS>_<container>.log
    of the last launch before the client wrote config.yaml (earlier launches of the same tag are failed or
    replaced runs). Returns each server's logged version, arguments and Triton MoE config."""
    started = datetime.datetime.fromtimestamp((run / "config.yaml").stat().st_mtime)
    launches: dict[str, list[Path]] = {}
    for f in LOGS_DIR.glob(f"vllm_server_{run.name}_*_gpt-oss-vllm-gpu*.log"):
        ts = f.name[len(f"vllm_server_{run.name}_"):].split("_gpt-oss-vllm-gpu")[0]
        if re.fullmatch(r"\d{8}_\d{6}", ts) and datetime.datetime.strptime(ts, "%Y%m%d_%H%M%S") <= started:
            launches.setdefault(ts, []).append(f)
    if not launches:
        return None
    ts = max(launches)
    servers = []
    for f in sorted(launches[ts], key=lambda f: int(f.stem.rsplit("gpu", 1)[1])):
        text = f.read_text(errors="replace")
        args = re.search(r"non-default args: (\{.*\})\s*$", text, re.M)
        version = re.search(r"Initializing a V1 LLM engine \(v([^)]+)\)", text)
        tuned = re.search(r"Using configuration from (\S+) for MoE layer", text)
        default = re.search(r"Using default MoE config.*Config file not found at (\S+)", text)
        if not args:
            sys.exit(f"{f}: no 'non-default args' line; not a vLLM server log")
        servers.append({
            "container": "gpt-oss" + f.stem.split("_gpt-oss", 1)[1],
            "log": f"logs/{f.name}", "vllm_version": version[1] if version else None,
            "non_default_args": ast.literal_eval(args[1]),
            "moe_config": (f"tuned: {Path(tuned[1]).name}" if tuned else
                           f"vLLM default (no tuned file {Path(default[1].rstrip(',.')).name})" if default else None),
            "path": f})
    return {"timestamp": ts, "servers": servers}


def point_layout(run: Path) -> dict:
    """How the point's servers were laid out, from server_configs/servers.json (or the folder name)."""
    rec = run / "server_configs/servers.json"
    if rec.exists():
        doc = json.loads(rec.read_text())
        opts, servers = doc.get("options", {}), doc["servers"]
        if not servers:
            sys.exit(f"{rec}: no servers recorded")
        bad = [f"{k}={opts[k]}" for k in ("SPEC", "PD", "EP", "MOE_FUSE", "EP_FIX", "PROFILE")
               if opts.get(k) not in (None, "", "0")] + ([f"PD_REMOTE={opts['PD_REMOTE']}"] if opts.get("PD_REMOTE") else []) \
            + ([f"A2A={opts['A2A']}"] if opts.get("A2A") else [])
        mounts = [m for s in servers for m in s.get("mounts", []) if "patches" in m or "fused_moe" in m or "gpt_oss.py" in m]
        if bad or mounts:
            sys.exit(f"{run}: run with {', '.join(bad + mounts)}. This script discloses only the default stock-vLLM "
                     "layout (no patches, speculative decoding, P/D or expert parallelism). A patched vLLM must also be "
                     "publicly available (Submission Rules §7.2).")
        strip = lambda a: [x for i, x in enumerate(a) if x != "--port" and (i == 0 or a[i - 1] != "--port")]
        args0 = strip(servers[0]["args"])
        if any(strip(s["args"]) != args0 for s in servers) or len({s["image_id"] for s in servers}) != 1:
            sys.exit(f"{rec}: the servers of this point were not launched identically")
        env0 = sorted(e for e in servers[0]["env"] if not e.startswith(("HIP_VISIBLE_DEVICES=", "VLLM_PORT=")))
        tp = int(arg_value(args0, "--tensor-parallel-size") or 1)
        dp_in = int(arg_value(args0, "--data-parallel-size") or 1)
        bound = all(s.get("cpuset_mems") not in (None, "") for s in servers)
        return {"servers": len(servers), "tp": tp, "dp": len(servers) * dp_in, "args": args0, "env": env0,
                "seqs": arg_value(args0, "--max-num-seqs"), "numa": bound, "source": "server_configs/servers.json",
                "image_digests": doc.get("image_digests", []), "moe": None, "logged": None}
    m = RUN_TAG_RE.match(run.name)
    if not m:
        sys.exit(f"{run}: no server_configs/servers.json (runs from run_benchmark.sh write it) and the folder name is "
                 "not a default results/<offline|conc<C>>_<N>x_tp<TP> run, so the layout is unknown")
    n, tp = int(m[2]), int(m[3])
    env, flags = static_settings()
    args = ["serve"] + [w for f in flags for w in shlex.split(f.replace("<TP of the point>", str(tp)))]
    logged = server_logs(run)
    if logged is None:
        WARNINGS.append(f"{run.name}: no server_configs/servers.json and no server logs in {LOGS_DIR}; layout "
                        f"({n} server(s), TP{tp}) and settings taken from the folder name and run_benchmark.sh. "
                        "Make sure the run used default options.")
        return {"servers": n, "tp": tp, "dp": n, "args": args, "env": sorted(env),
                "seqs": arg_value(args, "--max-num-seqs"), "numa": tp == 1, "moe": None,
                "source": "folder name + run_benchmark.sh (no servers.json)", "image_digests": [], "logged": None}
    srv = logged["servers"]
    nd = [{k: v for k, v in s["non_default_args"].items() if k != "port"} for s in srv]   # port: 8000 + i
    if len(srv) != n or any(int(a.get("tensor_parallel_size", 1)) != tp for a in nd):
        sys.exit(f"{run}: the server logs of launch {logged['timestamp']} show {len(srv)} server(s) with TP "
                 f"{sorted({a.get('tensor_parallel_size', 1) for a in nd})}, but the folder name says {n} x TP{tp}")
    bad = [k for a in nd for k in ("speculative_config", "enable_expert_parallel", "kv_transfer_config")
           if a.get(k)]
    if bad or any(a != nd[0] for a in nd):
        sys.exit(f"{run}: servers logged {sorted(set(bad)) or 'different arguments'}; this script discloses only "
                 "identically launched stock-vLLM servers")
    moe = sorted({s["moe_config"] for s in srv if s["moe_config"]})
    print(f"{run.name}: server launch {logged['timestamp']} ({len(srv)} log(s) in {LOGS_DIR})")
    return {"servers": n, "tp": tp, "dp": n, "args": args, "env": sorted(env), "numa": tp == 1,
            "seqs": str(nd[0].get("max_num_seqs", arg_value(args, "--max-num-seqs"))), "moe": "; ".join(moe) or None,
            "source": "vLLM server logs + run_benchmark.sh (no servers.json)", "image_digests": [], "logged": logged}


def checkpoint_scheme(model_host: Path) -> dict:
    q = json.loads((model_host / "config.json").read_text()).get("quantization_config") or {}
    excl = " ".join(q.get("exclude") or [])
    g = q.get("global_quant_config") or {}
    w, a = g.get("weight") or {}, g.get("input_tensors") or {}
    return {"method": q.get("quant_method", "?"), "quark": q.get("version", "?"),
            "weight": f"{w.get('dtype')} {w.get('qscheme')} {'dynamic' if w.get('is_dynamic') else 'static'}",
            "act": f"{a.get('dtype')} {a.get('qscheme')} {'dynamic' if a.get('is_dynamic') else 'static'}",
            "observer": w.get("observer_cls", "?"), "attention_quantized": "self_attn" not in excl,
            "router_excluded": "router" in excl, "lm_head_excluded": "lm_head" in excl,
            "kv_scales": bool(q.get("kv_cache_quant_config"))}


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
    """§4.4 / §8.3 block from the client's steady_state result."""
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
def shared_files(model_host: Path, client_sha: str, hw: dict) -> dict:
    """system-level descriptor parts, system_power.json and the src/ + documentation/ contents."""
    scheme = checkpoint_scheme(model_host)
    tdp = KNOWN_CPU_TDP.get(hw["cpu_model"])
    if os.environ.get("MLPERF_CPU_TDP_W"):
        tdp = (int(need("MLPERF_CPU_TDP_W")), need("MLPERF_CPU_TDP_SOURCE"))
    if not tdp:
        sys.exit(f"Unknown CPU '{hw['cpu_model']}': set MLPERF_CPU_TDP_W and MLPERF_CPU_TDP_SOURCE (the vendor's spec page)")
    if hw["gpu_count"] != 8 or "MI300X" not in hw["gpu_model"]:
        sys.exit(f"Expected 8x AMD Instinct MI300X, found {hw['gpu_count']}x {hw['gpu_model']}")
    if not hw["dimms"]:
        sys.exit("`sudo dmidecode` is not available here: set MLPERF_HOST_MEMORY, e.g. "
                 "'24x 96 GB DDR5-4800 RDIMM (part number), 1 per channel'")
    avail = need("MLPERF_AVAIL_URL")
    if not avail.startswith(("https://", "http://")):
        sys.exit("MLPERF_AVAIL_URL must be a URL")
    cooling = os.environ.get("MLPERF_COOLING", "air")
    vllm = (sh(f"docker run --rm --network none --entrypoint python3 {IMAGE} -c 'import vllm; print(vllm.__version__)' 2>/dev/null").splitlines() or ["?"])[-1]
    rocm = sh(f"docker run --rm --network none --entrypoint cat {IMAGE} /opt/rocm/.info/version") or "?"
    digest = sh(f"docker image inspect --format '{{{{index .RepoDigests 0}}}}' {IMAGE}") or IMAGE
    env, flags = static_settings()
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
    }
    system = {
        "submitter_org_names": need("MLPERF_ORG"),
        "system_name": need("MLPERF_SYSTEM_NAME"),
        "shortened_system_name": os.environ.get("MLPERF_SHORT_NAME") or need("MLPERF_SYSTEM_NAME")[:32],
        "division": "Standardized",
        "system_availability_status": os.environ.get("MLPERF_AVAIL_STATUS", "Available"),
        "availability_url": avail, "system_size": "8 accelerators",
        "system_node_ensemble_count": 1, "system_node_ensemble_total": 1,
        "serving_framework": f"vLLM {vllm} (image {digest})", "node_types": [node], "disaggregated": False,
        # The checker requires every field but the parallelism ones to be the same at every point
        # (system-description-consistency), so these two describe both layouts; each point's own
        # layout is in its config_summary / config_summary_notes and server_configs/servers.json.
        "endpoint_url": "http://localhost:8000/v1/completions and up, one port per vLLM server (8000-8007 for 8 TP1 "
                        "servers, 8000 for one TP8 server); client and servers on the same node",
        "node_config": "1 node, 8x AMD Instinct MI300X, vLLM servers started by run_benchmark.sh: per point either 8 "
                       "servers with TP=1 (one per GPU, each bound to its GPU's NUMA node) or 1 server with TP=8 "
                       "(see config_summary)",
    }
    power = {
        "system_desc_id": system["system_name"], "cooling": cooling,
        "node_sets": [{
            "node_set_id": 0, "system_node_ensemble_id": 0, "nodes_provisioned": 1, "power_method": "component_sum",
            "components": {
                "cpu": {"model": hw["cpu_model"], "count_per_node": hw["sockets"],
                        "tdp_per_unit": {"value_w": tdp[0], "source_type": "vendor_spec", "source": tdp[1]}},
                "accelerator": {"model": "AMD Instinct MI300X", "count_per_node": 8,
                                "tdp_per_unit": {"value_w": MI300X_TDP[0], "source_type": "vendor_spec",
                                                 "source": MI300X_TDP[1]}},
                "scale_up_network": {"method": "none"}}}],
        "scale_out": {"present": False},
    }
    attn = ("MoE experts and attention q/k/v/o projections" if scheme["attention_quantized"]
            else "MoE experts (attention kept in BF16)")
    kept = " and ".join(x for x, on in (("the MoE router", scheme["router_excluded"]), ("lm_head", scheme["lm_head_excluded"])) if on)
    kv = ("calibrated KV-cache scales from the checkpoint" if scheme["kv_scales"] else
          "scale 1.0 (the checkpoint has no KV-cache scales; attention q and softmax-probability scales are also 1.0)")
    calib_file = Path(os.environ.get("CALIB_PARQUET") or model_host.parent / "calibration_unique_sampled1024.parquet")
    calib_md5 = hashlib.md5(calib_file.read_bytes()).hexdigest() if calib_file.exists() else CALIB_MD5
    if calib_md5 != CALIB_MD5:
        sys.exit(f"{calib_file} is not the MLPerf calibration set (md5 {calib_md5})")
    model_notes = (f"openai/gpt-oss-120b post-training quantized to FP8 with AMD Quark {scheme['quark']} on the MLPerf "
                   f"calibration set: {scheme['weight']} weights, {scheme['act']} activations on {attn}; {kept} kept in BF16. "
                   f"FP8 KV cache, {'calibrated scales' if scheme['kv_scales'] else 'scale 1.0'}.")
    calibration = f"""= Weight transformation: gpt-oss-120b to FP8 (post-training quantization)

Rules §2.9.3: post-training quantization using only the published MLPerf calibration set.

* Starting point: `openai/gpt-oss-120b` as published (MXFP4 MoE experts, BF16 elsewhere), downloaded from the
  MLCommons storage with md5 checks (`src/vllm/scripts/mlc_download.sh`).
* Tool: AMD Quark {scheme['quark']}, example `quantize_quark.py` (Quark `release/0.12`), run by
  `src/vllm/scripts/quantize_fp8.sh` in the `{IMAGE}` image. `src/vllm/scripts/patch_quark_mlperf_calib.py`
  replaces Quark's calibration dataloader with one that reads the MLPerf calibration parquet.
* Calibration data: all 1,024 pre-tokenized prompts of the MLPerf gpt-oss-120b calibration set
  `acc/calibration_unique_sampled1024.parquet` (md5 `{calib_md5}`). No other data.
* Scheme: weights {scheme['weight']}, input activations {scheme['act']} ({scheme['observer']}), on {attn}.
* Kept in BF16: {kept or 'nothing'}.
* KV cache: stored in FP8 e4m3 by vLLM (`--kv-cache-dtype fp8`) with {kv}.
* Output: a Hugging Face format Quark checkpoint, served with `--quantization {scheme['method']}`.
* Every component of the original checkpoint is kept; no pruning, no fine-tuning.
"""
    readme = f"""# gpt-oss-120b on 8x AMD Instinct MI300X with vLLM: how to reproduce each point

Client and servers run on the same node. The setup README is `SETUP_README.md`.

1. **Model.** `scripts/quantize_fp8.sh` builds the FP8 checkpoint from `openai/gpt-oss-120b` with the MLPerf
   calibration set (docs/calibration.adoc).
2. **One point.** `scripts/run_benchmark.sh` starts the vLLM servers (`{IMAGE}`), runs the MLPerf Endpoints
   reference client (`https://github.com/mlcommons/endpoints` at `{client_sha}`, unmodified) with
   `configs/gpt_oss_120b_accuracy.yaml` (`--mode both`: performance, then accuracy on the same servers) or
   `configs/gpt_oss_120b_perf.yaml` (performance only), and stops the servers:

   ```bash
   ACCURACY=1 CONCURRENCY=<C> TP=<1|8> N_SAMPLES=<6396 x passes> ./scripts/run_benchmark.sh   # fixed concurrency, with accuracy
              CONCURRENCY=<C> TP=<1|8> N_SAMPLES=<6396 x passes> ./scripts/run_benchmark.sh   # performance only
   ACCURACY=1 ./scripts/run_benchmark.sh                                                        # dedicated Offline run
   ```

   `TP=1` runs 8 servers, one per GPU, each bound to its GPU's NUMA node; `TP=8` runs one server on all 8 GPUs.
3. **Launch evidence.** For these historical points, `server_configs/servers_from_logs.json`
   contains each server's start-up "non-default args" and MoE configuration, with the original logs
   under `server_configs/logs/`. The runs predate the recorder: the sweep started on 2026-10-21
   at 20:08 UTC, recording support was added in commit 5e4f3a2 at 20:43 UTC, and this node pulled
   it on 2026-10-22 at 17:32 UTC, after the measurements. The packaged script includes later
   recording support; it is not the unchanged measurement-time script.
   Environment and GPU/CPU binding are inferred from the launch script, not recorded by Docker.
   The JSON includes the image ID and digest inspected during disclosure generation; those values
   are not contemporaneous proof of the historical container image. Future runs record Docker
   launch details in `server_configs/servers.json`.
4. **Triton MoE configuration.** r32 (TP8, N=360) used built-in default tile sizes.
   Its original server log explicitly reports "Using default MoE config" and that the file
   was absent from both the mounted directory and the installed vLLM configuration directory.
   No tuned N=360 file is supplied. TP1 points used the supplied tuned N=2880 file in `moe_configs/`.
"""
    software = f"""# Software disclosure: gpt-oss-120b on 8x AMD Instinct MI300X

| Component | Version |
|---|---|
| Serving framework | {system["serving_framework"]}, stock (no patches) |
| Accelerator software | {node["inference_backend"]} |
| GPU driver | {node["driver"]} |
| Operating system | {node["operating_system"]} |
| Benchmark client | mlcommons/endpoints at commit {client_sha}, unmodified |
| vLLM serve arguments (every server) | `{" ".join(flags)} --port <8000 + server index>` |
| Server environment variables | {", ".join(f"`{e}`" for e in env)}, `HIP_VISIBLE_DEVICES=<the server's GPUs>` |
| Parallelism | per point: 8 servers with tensor parallel 1, or 1 server with tensor parallel 8 (each point's `system_desc.json` and `server_configs/servers_from_logs.json` for historical points, or `servers.json` for recorded points); no expert parallelism |
| Triton MoE config | Kernel tile sizes only. Tensor parallel 1 points: the tuned `src/vllm/moe_configs/E=128,N=2880,device_name=AMD_Instinct_MI300X,dtype=fp8_w8a8.json`, from vLLM's `benchmark_moe.py` on random tensors (`scripts/tune_moe_triton.sh`). Tensor parallel 8 points: no tuned file exists for their per-GPU shape (N=360) and vLLM ships none for MI300X, so vLLM used its built-in default tile sizes (its log says "Using default MoE config"). Each point's `system_desc.json` and `server_configs/` state which one its servers loaded. |
| KV cache | FP8 e4m3, {kv}; prefix caching off |
| Speculative decoding | none |
| Model | openai/gpt-oss-120b, post-training quantized to FP8 (docs/calibration.adoc) |

For historical points, server arguments and MoE selection are supported by the copied start-up logs.
Environment and CPU/GPU binding are script-derived, not original Docker recordings.
Image IDs and digests inspected during disclosure generation do not establish the historical image.
Hardware detection describes the current node; when amending older results, retain the original
run-time driver and operating-system disclosures rather than substituting a later node upgrade.
"""
    return {"system": system, "power": power, "calibration": calibration, "readme": readme,
            "software": software, "model_notes": model_notes}


def image_identity() -> dict:
    out = sh(f"docker image inspect --format '{{{{.Id}}}} {{{{.Created}}}} {{{{range .RepoDigests}}}}{{{{.}}}},{{{{end}}}}' "
             f"{IMAGE}").split()
    return {"image_id": out[0] if out else None, "created": out[1] if len(out) > 1 else None,
            "image_digests": [d for d in out[2].split(",") if d] if len(out) > 2 else []}


def write_shared(run: Path, files: dict) -> None:
    src = run / "src/vllm"
    if src.exists():
        shutil.rmtree(src)
    (src / "scripts").mkdir(parents=True)
    (src / "configs").mkdir()
    (src / "moe_configs").mkdir()
    (src / "README.md").write_text(files["readme"])
    shutil.copyfile(SETUPS / "README.md", src / "SETUP_README.md")
    shutil.copyfile(SETUPS / "site.env.example", src / "site.env.example")
    for f in SHARED_SCRIPTS:
        shutil.copyfile(SETUPS / "scripts" / f, src / "scripts" / f)
    for f in SHARED_CONFIGS:
        shutil.copyfile(SETUPS / f, src / "configs" / f)
        shutil.copyfile(SETUPS / f, src / f)
    for f in sorted((SETUPS / "moe_configs").glob("*.json")):
        shutil.copyfile(f, src / "moe_configs" / f.name)
    (run / "documentation").mkdir(exist_ok=True)
    (run / "documentation/software_disclosure.md").write_text(files["software"])
    (run / "documentation/calibration.adoc").write_text(files["calibration"])
    (run / "system_power.json").write_text(json.dumps(files["power"], indent=2) + "\n")


# ---------------------------------------------------------------- per point
def write_point(run: Path, files: dict, c_min: int, c_max: int, offline: str, cohort: str) -> None:
    summary = json.loads((run / "performance/result_summary.json").read_text())
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    settings, runtime = cfg.get("settings", {}), cfg.get("settings", {}).get("runtime", {})
    issued = summary.get("n_samples_issued") or 0
    if issued % DATASET_SIZE or issued == 0:
        sys.exit(f"{run}: {issued} samples is not a whole number of passes over {DATASET_SIZE} (rules §6.4)")
    if (runtime.get("scheduler_random_seed"), runtime.get("dataloader_random_seed")) != \
            (SEEDS["scheduler_rng_seed"], SEEDS["sample_index_rng_seed"]):
        sys.exit(f"{run}: the run did not use seed set {SEED_SET_ID} (client submission_ref ruleset)")
    if (settings.get("warmup") or {}).get("enabled"):
        sys.exit(f"{run}: client warmup was on; this script declares warmup disabled (§6.3.1 forbids unsalted "
                 "performance prompts)")
    pattern = str((settings.get("load_pattern") or {}).get("type", ""))
    dedicated = offline == "dedicated"
    if dedicated != (pattern == "max_throughput"):
        sys.exit(f"{run}: load pattern {pattern!r}; --offline dedicated is for the max_throughput (Offline) run only")
    conc = DATASET_SIZE if dedicated else int(settings["load_pattern"]["target_concurrency"])
    if offline == "elected" and conc != c_max:
        sys.exit(f"{run}: only the C_max point ({c_max}) can be elected as the Offline result (§5.7.2)")
    if not dedicated and (cfg.get("model_params") or {}).get("streaming") != "on":
        sys.exit(f"{run}: fixed-concurrency points must stream (§6.5)")
    lay = point_layout(run)
    if lay["dp"] * lay["tp"] != 8:
        sys.exit(f"{run}: DP{lay['dp']} x TP{lay['tp']} does not engage the 8 GPUs (§9.1 maximal engagement)")
    region = "submitters_choice" if dedicated else region_of(conc, c_min, c_max)
    min_ms = 600000 if conc <= 32 else 1200000
    point = {
        "concurrency": conc, "region": region, "dataset": "mlperf_gpt_oss_performance",
        "dataset_name": "MLPerf gpt-oss-120b performance set (perf_eval_ref.parquet, 6,396 prompts)",
        "dataset_type": "Performance",
        "dataset_link": "https://inference.mlcommons-storage.org/index.html#gpt-oss-benchmark",
        "division": "Standardized", "max_supported_concurrency": c_max, "model_name": "gpt-oss-120b",
        "model_precision": "FP8", "link_to_model": "https://huggingface.co/openai/gpt-oss-120b",
        "link_to_model_transformation": os.environ.get("MLPERF_MODEL_TRANSFORMATION_URL", "docs/calibration.adoc"),
        "model_notes": files["model_notes"], "seed_set": SEED_SET_ID, "target_cohort": cohort,
        "shared_src": "src/vllm", "shared_docs": "docs",
        "runtime_settings": {
            "load_pattern": "max_throughput" if dedicated else "concurrency",
            "min_duration_ms": min_ms, "min_sample_count": DATASET_SIZE,
            "stream_all_chunks": bool((settings.get("client") or {}).get("stream_all_chunks")),
            "runtime": SEEDS,
        },
        "warmup": {"duration_s": 0, "requests_issued": 0, "requests_completed": 0,
                   "data_source": "none; warmup disabled", "concurrency": 0,
                   "initialization_steps": [f"{lay['servers']} vLLM server(s) started (CUDA graphs captured) and "
                                            "answered /v1/models and an `inference-endpoint probe` before the run"]},
    }
    if offline != "none":
        point["offline"] = offline
    block = steady_state_block(summary, min_ms / 1000)
    if block:
        point["steady_state"] = block
    ports = "http://localhost:8000" if lay["servers"] == 1 else f"http://localhost:8000-{8000 + lay['servers'] - 1}"
    binding = ("each bound to its GPU's NUMA node" if lay["numa"] else "not bound to a NUMA node (spans both)")
    desc = {
        **files["system"],
        "max_supported_concurrency": c_max,
        "tensor_parallel": lay["tp"], "pipeline_parallel": 1, "expert_parallel": 1, "data_parallel": lay["dp"],
        "batch": int(lay["seqs"]) if (lay["seqs"] or "").isdigit() else 0,
        "config_summary": f"TP{lay['tp']} PP1 EP1 DP{lay['dp']}",
        "config_summary_notes": f"This point: {lay['servers']} vLLM server(s) with TP={lay['tp']} on {ports.split('//')[1]}, "
                                f"{binding}; the client spreads requests round-robin. Server environment: {', '.join(lay['env'])}; "
                                f"prefix caching off; FP8 KV cache."
                                + (f" Triton MoE config: {lay['moe']}." if lay["moe"] else "")
                                + (" Exact launch: server_configs/servers.json." if lay["source"].startswith("server_configs")
                                   else " Launch as vLLM logged it: server_configs/servers_from_logs.json and "
                                        "server_configs/logs/." if lay["logged"] else
                                   f" Launch reconstructed ({lay['source']}): server_configs/servers_reconstructed.json."),
    }
    sc = run / "server_configs"
    if lay["logged"]:   # no recording: the launch as vLLM logged it, with the logs
        sc.mkdir(exist_ok=True)
        (sc / "servers_reconstructed.json").unlink(missing_ok=True)
        (sc / "logs").mkdir(exist_ok=True)
        image = image_identity()
        launched = datetime.datetime.strptime(lay["logged"]["timestamp"], "%Y%m%d_%H%M%S")
        if image["created"] and image["created"][:19] > launched.isoformat():
            WARNINGS.append(f"{run.name}: {IMAGE} on this node was built after the run ({image['created']}); "
                            "its ID / digest may not be the image the run used")
        servers = []
        for s in lay["logged"]["servers"]:
            shutil.copyfile(s["path"], sc / s["log"])
            servers.append({k: v for k, v in s.items() if k != "path"})
        (sc / "servers_from_logs.json").write_text(json.dumps({
            "note": "Not recorded at launch: this point was run before run_benchmark.sh recorded "
                    "server_configs/servers.json. Each server's arguments and Triton MoE config are what vLLM "
                    "logged at start-up (its 'non-default args' line), copied from the server logs in logs/. "
                    "Environment, GPU and CPU binding are inferred from scripts/run_benchmark.sh, not Docker "
                    "recordings. Image ID, creation time and digests are from disclosure-time inspection of "
                    "the image tag on this node, not proof of the historical container image.",
            "launch_timestamp": lay["logged"]["timestamp"], "image": IMAGE, **image,
            "tensor_parallel": lay["tp"], "env": lay["env"],
            "gpu_and_cpu_binding": ("server i on GPU i (HIP_VISIBLE_DEVICES=i), CPUs and memory bound to the GPU's "
                                    "NUMA node" if lay["tp"] == 1 else
                                    "one server on GPUs 0-7 (HIP_VISIBLE_DEVICES=0,...,7), not bound to a NUMA node"),
            "servers": servers}, indent=2) + "\n")
    elif not (sc / "servers.json").exists():   # keep the reconstructed launch beside the point
        sc.mkdir(exist_ok=True)
        (sc / "servers_reconstructed.json").write_text(json.dumps(
            {"note": "Reconstructed from the run folder name and run_benchmark.sh; no recording was made",
             "servers": lay["servers"], "tensor_parallel": lay["tp"], "args": lay["args"], "env": lay["env"]},
            indent=2) + "\n")
    (run / "point.yaml").write_text(yaml.safe_dump(point, sort_keys=False, width=120))
    (run / "system_desc.json").write_text(json.dumps(desc, indent=2) + "\n")
    write_shared(run, files)
    print(f"{run}: concurrency {conc}, region {region}, offline {offline}, {lay['servers']} server(s) x TP{lay['tp']} "
          f"({lay['source']}), steady state {(block or {}).get('status', 'n/a (Offline)')}")


def main() -> None:
    global LOGS_DIR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", type=Path)
    ap.add_argument("--c-max", type=int)
    ap.add_argument("--c-min", type=int, default=32)
    ap.add_argument("--offline", choices=["none", "elected", "dedicated"], default="none")
    ap.add_argument("--logs-dir", type=Path, default=LOGS_DIR, help="run_benchmark.sh's logs/ (server logs of runs "
                    "without server_configs/servers.json; default %(default)s)")
    ap.add_argument("--show", action="store_true", help="print system_desc (shared part), system_power.json and "
                    "calibration.adoc; write nothing")
    a = ap.parse_args()
    LOGS_DIR = a.logs_dir.resolve()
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
                      str(Path(os.environ.get("DATA_DIR", SETUPS / "data")) / "gpt-oss-120b-w-fp8-a-fp8-attn-fp8")))
    if not (model_host / "config.json").exists():
        sys.exit(f"No checkpoint at {model_host}: set MODEL_HOST")
    client_sha = (shas.pop() if shas else None) or "d3c57f2"
    files = shared_files(model_host, client_sha, detect_hardware())
    if a.show:
        print(json.dumps(files["system"], indent=2), json.dumps(files["power"], indent=2), files["calibration"], sep="\n")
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
