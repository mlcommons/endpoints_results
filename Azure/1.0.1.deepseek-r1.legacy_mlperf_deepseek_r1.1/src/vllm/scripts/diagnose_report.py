#!/usr/bin/env python3
"""Summarizes a diagnose.sh folder next to our reference run, step by step.

Usage: python3 scripts/diagnose_report.py logs/diagnose_<host>_<time> [reference folder]
The reference defaults to diagnose_reference/mi300x-02/ (our node behind the guide's numbers). Writes
summary.json (every number, for comparing runs) and summary.txt (the comparison) into the folder, and prints
summary.txt. A step that did not run or failed shows as missing; the rest is still reported.
"""
import csv
import glob
import gzip
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

CATS = [("comm", r"nccl|rccl|cross_device|all_gather|allgather|reduce_scatter|all_reduce|allreduce|"
                  r"epdispatch|epcombine|convertdispatch|convertcombine"),   # the last four: MoRI's MoE token exchange
        ("moe", r"moe|topk|top_k|sorting|expert"), ("attn", r"mla|attn|fmha|flash|paged"),
        ("gemm", r"gemm|cijk|matmul|blockscale|wvsplitk|_mm_")]
BUCKETS = [(4000, 99999), (3000, 4000), (2000, 3000), (1000, 2000), (500, 1000), (200, 500), (50, 200)]


def read(p):
    try:
        return Path(p).read_text(errors="replace")
    except OSError:
        return None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def first_num(s):
    m = re.search(r"-?\d+(?:\.\d+)?", s or "")
    return float(m.group()) if m else None


# ----------------------------------------------------------------------------------------------------------
# Parsers, one per file diagnose.sh writes
# ----------------------------------------------------------------------------------------------------------
def parse_state(text):
    if not text:
        return None
    sec, cur = {}, None
    for line in text.splitlines():
        if line.startswith("=== "):
            cur = line[4:].strip(); sec[cur] = []
        elif cur:
            sec[cur].append(line)
    body = {k: "\n".join(v).strip() for k, v in sec.items()}
    lscpu = body.get("lscpu", "")
    def lv(key):
        m = re.search(rf"^{re.escape(key)}:\s*(.+)$", lscpu, re.M)
        return m.group(1).strip() if m else None
    fw, gpu = {}, None
    for line in body.get("amd-smi firmware", "").splitlines():
        if re.match(r"\s*GPU: \d+", line):
            gpu = int(line.split(":")[1])
        m = re.search(r"FW_ID: (\S+)", line)
        if m and gpu == 0:
            fid = m.group(1)
        m2 = re.search(r"FW_VERSION: (\S+)", line)
        if m2 and gpu == 0:
            fw[fid] = m2.group(1)
    ifwi = re.search(r"IFWI:\s*\n\s*NAME: (.+)\n(?:.*\n){0,3}?\s*VERSION: (\S+)", body.get("amd-smi static", ""))
    links = re.findall(r"^GPU(\d)\s+\S+\s+(\d+ Gb/s)\s+(\d+ Gb/s)\s+(\S+)", body.get("amd-smi xgmi", ""), re.M)
    met = body.get("amd-smi metric (pcie, ecc, xgmi errors)", "")
    static = body.get("amd-smi static", "")
    def counted(xs):
        return ", ".join(f"{v} x{n}" for v, n in sorted(Counter(xs).items())) or None
    topo = body.get("rocm-smi topology", "")
    link = topo.split("Link Type between two GPUs", 1)[1].split("\n", 1)[-1].split("=====")[0] if "Link Type between two GPUs" in topo else ""
    pairs = [x for l in link.splitlines() if l.startswith("GPU") for x in l.split()[1:] if x != "0"]
    use = body.get("gpu use at start", "")
    vram_used = [int(x) for x in re.findall(r"\s(\d+) MB\s+\d+ MB\s+\d+ MB", use)]
    gfx_busy = [int(x) for x in re.findall(r"MHz\s+(\d+) %", use)]
    cmdline = body.get("kernel command line") or ""
    return {
        "image_digest": (re.search(r"@(sha256:[0-9a-f]{64})", body.get("vllm image", "")) or [None, None])[1],
        "image_id": (re.search(r"(sha256:[0-9a-f]{64})\s*$", body.get("vllm image", "")) or [None, None])[1],
        "driver_packages": dict(re.findall(r"^(amdgpu-dkms|amdgpu-dkms-firmware|rocm-core)\s+(\S+)$", body.get("host packages", ""), re.M)) or None,
        "power_cap": counted(re.findall(r"MAX_POWER_LIMIT: (\d+ W)", static)),
        "vram": counted(re.findall(r"VRAM:\s*\n(?:.*\n){0,4}?\s*SIZE: (\d+ MB)", static)),
        "partition": counted(f"{a}/{m}" for a, m in zip(re.findall(r"ACCELERATOR_PARTITION: (\S+)", body.get("amd-smi partition", "")),
                                                      re.findall(r"MEMORY_PARTITION: (\S+)", body.get("amd-smi partition", "")))),
        "xgmi_pairs": f"{pairs.count('XGMI')} of {len(pairs)} GPU pairs XGMI" if pairs else None,
        "iommu": " ".join(w for w in cmdline.split() if "iommu" in w) or "(none on the kernel command line)",
        "vram_used_at_start_mb_max": max(vram_used) if vram_used else None,
        "gfx_busy_at_start_pct_max": max(gfx_busy) if gfx_busy else None,
        "rccl_topology_file": (lambda t: None if not t else ("none" if t == "none" else
                               t.splitlines()[0].split(" sha256 ")[0].rsplit("/", 1)[-1] + ", XGMI " +
                               ", ".join(" x".join(reversed(l.split())) for l in t.splitlines()[1:])))(body.get("rccl topology file")),
        "other_containers_at_start": [l for l in body.get("containers at start", "").splitlines() if l.strip() and not l.startswith("k8s_")],
        "os": body.get("os", "").replace("PRETTY_NAME=", "").strip('"') or None,
        "kernel": (body.get("uname", "").split() or [None, None, None])[2],
        "amdgpu": body.get("amdgpu driver") or None,
        "kernel_cmdline": " ".join(w for w in (body.get("kernel command line") or "").split()
                                   if not w.startswith(("root=", "BOOT_IMAGE=", "resume="))) or None,
        "numa_balancing": body.get("numa_balancing"),
        "thp": body.get("transparent hugepages"),
        "cpu_governor": body.get("cpu frequency governor"),
        "cpu_model": lv("Model name"), "cpus": lv("CPU(s)"), "numa_nodes": lv("NUMA node(s)"),
        "gpu_pci_ids": dict(Counter(re.findall(r"1002:74[0-9a-f]{2}", body.get("gpu pci ids", "")))),
        "gpu_numa_nodes": re.findall(r"numa_node (-?\d+)", body.get("gpu numa nodes", "")),
        "image": body.get("vllm image"),
        "firmware_gpu0": fw or None,
        "ifwi": {"name": ifwi.group(1).strip(), "version": ifwi.group(2)} if ifwi else None,
        "xgmi_links": [{"gpu": int(g), "bit_rate": b, "max_bw": m, "type": t} for g, b, m, t in links] or None,
        "pcie": sorted({f"x{w} {sp.strip()}" for w, sp in zip(re.findall(r"^\s*WIDTH: (\S+)", met, re.M),
                                                              re.findall(r"^\s*SPEED: ([^\n]+)", met, re.M))}) or None,
        "pcie_replays": sum(int(x) for x in re.findall(r"REPLAY_COUNT: (\d+)", met)) if "REPLAY_COUNT" in met else None,
        "ecc_uncorrectable": sum(int(x) for x in re.findall(r"TOTAL_UNCORRECTABLE_COUNT: (\d+)", met)) if "ECC" in met else None,
        "ecc_correctable": sum(int(x) for x in re.findall(r"TOTAL_CORRECTABLE_COUNT: (\d+)", met)) if "ECC" in met else None,
    }


def parse_node_check(text):
    if not text:
        return None
    rows = {}
    for line in text.splitlines():
        m = re.match(r"^(\S.*?)\s{2,}([\d.]+) (\S+)\s+\(?([\d.]+) to ([\d.]+)\)?\s+([\d.]+)\s+(\d+)%", line)
        if m:
            rows[m.group(1)] = {"median": float(m.group(2)), "unit": m.group(3), "slowest": float(m.group(4)),
                                "fastest": float(m.group(5)), "ours": float(m.group(6)), "speed_pct": int(m.group(7))}
    t = re.search(r"transports between GPUs: (.*?) \(ours", text)
    return {"tests": rows, "rccl_transports": t.group(1) if t else None}


def parse_rccl(text):
    """How RCCL sees the GPU links (node check's RCCL log): link speed it computes per GPU pair, channels it plans."""
    if not text:
        return None
    bw = re.search(r"System : maxBw ([\d.]+)", text)
    ch = re.search(r"Channel 00/(\d+) :\s+\d", text)
    return {"link_gbps": float(bw.group(1)) if bw else None, "channels": int(ch.group(1)) if ch else None,
            "topology_file": "Loading topology file" in text}


def parse_results(d):
    s = read(Path(d) / "result_summary.json")
    if not s:
        return None
    j = json.loads(s)
    osl = j.get("output_sequence_lengths") or {}
    return {"throughput_tps": j.get("tps"), "duration_s": (j.get("duration_ns") or 0) / 1e9,
            "completed": j.get("n_samples_completed"), "failed": j.get("n_samples_failed"),
            "median_tpot_ms": ((j.get("tpot") or {}).get("median") or 0) / 1e6 or None,
            "median_ttft_s": ((j.get("ttft") or {}).get("median") or 0) / 1e9 or None,
            "output_tokens_total": osl.get("total"), "output_tokens_avg": osl.get("avg"),
            "output_tokens_p90": (osl.get("percentiles") or {}).get("90.0"),
            "finish_reasons": j.get("finish_reason_counts")}


def parse_server_log(text):
    if not text:
        return None
    t = re.sub(r"\x1b\[[0-9;]*m", "", text)
    acc = [(int(a), int(d)) for a, d in re.findall(r"SpecDecoding metrics:.*?Accepted: (\d+) tokens, Drafted: (\d+) tokens", t)]
    stats = []
    for m in re.finditer(r"(\d\d:\d\d:\d\d) \[log_stats\.rs:\d+\] Avg prompt tput: ([\d.]+) toks/s, Avg generation tput: ([\d.]+) "
                         r"toks/s, Reqs Running: (\d+), Waiting: (\d+), GPU KV cache used: ([\d.]+)%", t):
        stats.append((m.group(1), float(m.group(2)), float(m.group(3)), int(m.group(4)), int(m.group(5)), float(m.group(6))))
    curve = {}
    for lo, hi in BUCKETS:   # decode only (no prompt tokens), all requests admitted
        g = [(s[2], s[3]) for s in stats if s[1] == 0 and s[4] == 0 and lo <= s[3] < hi]
        if g:
            curve[f"{lo}-{hi if hi < 99999 else ''}"] = {"gen_tps": mean(x[0] for x in g), "running": mean(x[1] for x in g), "samples": len(g)}
    kv = [int(x.replace(",", "")) for x in re.findall(r"GPU KV cache size: ([\d,]+) tokens", t)]
    init = [float(x) for x in re.findall(r"init engine \(profile, create kv cache, warmup model\) took ([\d.]+) s", t)]
    comp = [float(x) for x in re.findall(r"\(compilation: ([\d.]+) s\)", t)]
    graph = [float(x) for x in re.findall(r"Graph capturing finished in ([\d.]+) secs", t)]
    def has(p):
        return bool(re.search(p, t))
    return {
        "kv_cache_tokens_min": min(kv) if kv else None, "kv_cache_tokens_max": max(kv) if kv else None,
        "mtp_acceptance": sum(a for a, _ in acc) / sum(d for _, d in acc) if acc and sum(d for _, d in acc) else None,
        "init_engine_s": statistics.median(init) if init else None,
        "compilation_s": statistics.median(comp) if comp else None,
        "graph_capture_s": statistics.median(graph) if graph else None,
        "peak_gen_tps": max((s[2] for s in stats), default=None),
        "peak_running": max((s[3] for s in stats), default=None),
        "peak_kv_used_pct": max((s[5] for s in stats), default=None),
        "decode_curve": curve,
        "preemption_lines": len(re.findall(r"preempt", t, re.I)),
        "checks": {"all2all MoRI": has(r"Using MoriAll2AllManager"), "AITER Fp8 MoE": has(r"Using AITER Fp8 MoE backend"),
                   "tuned GEMM file merged": has(r"a8w8_blockscale_tuned_gemm_dsr1_tp1\.csv"),
                   "pre-shuffled o_proj GEMM": has(r"pre-shuffled block-scale GEMM enabled"),
                   "MoE padding skip": has(r"MoE padding rows are skipped"),
                   "pciChipId 0x74a1": has(r"pciChipId: 0x74a1"), "304 CUs": has(r"CU count: 304")},
        "pci_chip_ids": sorted(set(re.findall(r"pciChipId: (0x[0-9a-f]+)", t))),
        "moe_backend": (re.search(r"Using (\w+) Fp8 MoE backend", t) or [None, None])[1],
        "errors": sorted(set(re.sub(r"^\(.*?\)\s*|\d\d-\d\d \d\d:\d\d:\d\d", "", l)[:160]
                             for l in t.splitlines() if re.search(r"\bERROR\b|Traceback|HSA_STATUS_ERROR", l)))[:15],
    }


def server_checks(text):
    """What the server log shows was actually in effect: the settings vLLM ran with and the kernels and paths it
    picked. Compared with our run of the same server type (dp8 or tp8) in diagnose_reference/*/server_checks.json."""
    if not text:
        return None
    t = re.sub(r"\x1b\[[0-9;]*m", "", text)
    def one(rx, default=None):
        m = re.search(rx, t)
        return m.group(1) if m else default
    tp, dp = one(r"tensor_parallel_size=(\d+)"), one(r"data_parallel_size=(\d+)")
    spec = re.search(r"SpeculativeConfig\(method='(\w+)'.*?num_spec_tokens=(\d+)", t)
    graphs, gmax = one(r"'cudagraph_mode': <CUDAGraphMode\.(\w+)"), one(r"'max_cudagraph_capture_size': (\d+)")
    kv = [int(x.replace(",", "")) for x in re.findall(r"GPU KV cache size: ([\d,]+) tokens", t)]
    mem = re.search(r"Actual usage is ([\d.]+) GiB for consumed memory.*?([\d.]+) GiB for peak activation.*?([\d.]+) GiB", t)
    prefix = one(r"enable_prefix_caching=(\w+)")
    chip, cus = one(r"pciChipId: (0x[0-9a-f]+)"), one(r"CU count: (\d+)")
    return {
        "parallelism": f"TP{tp} DP{dp}" + (" EP" if "'enable_expert_parallel': True" in t else "") if tp else None,
        "KV cache dtype": one(r"kv_cache_dtype=(\w+)"),
        "speculative decoding": f"{spec.group(1)}, {spec.group(2)} token" if spec else "off",
        "CUDA graphs": f"{graphs}, up to {gmax} tokens" if graphs else None,
        "graphs captured": "yes" if "Graph capturing finished" in t else "no",
        "prefix caching": {"False": "off", "True": "on"}.get(prefix, prefix),
        "max batched tokens": one(r"'max_num_batched_tokens': (\d+)"),
        "GPU memory utilization": one(r"'gpu_memory_utilization': ([\d.]+)"),
        "attention kernels (decode)": one(r"\[rocm\.py:\d+\] Using (\w+) backend"),
        "attention kernels (prefill)": one(r"Using (\w+) MLA prefill backend"),
        "MoE kernels": one(r"Using (\w+) Fp8 MoE backend"),
        "MoE token exchange": one(r"Using (\w+) all2all manager", "none"),
        "tuned GEMM file": "loaded" if "a8w8_blockscale_tuned_gemm_dsr1_tp1.csv" in t else "not loaded",
        "pre-shuffled o_proj GEMM": "on" if "pre-shuffled block-scale GEMM enabled" in t else "off",
        "MoE padding skip": "on" if "MoE padding rows are skipped" in t else "off",
        "frontend": "Rust" if "Launching Rust frontend" in t else "Python",
        "engines": str(len(kv)) if kv else None,
        "KV cache tokens per engine": f"{min(kv):,}" if kv else None,
        "GPU": f"{chip}, {cus} CUs",
        "memory GiB: weights / activations / graphs": f"{mem.group(1)} / {mem.group(2)} / {mem.group(3)}" if mem else None,
    }


INFO_ONLY = ("memory GiB: weights / activations / graphs",)   # differs a little between nodes; shown, not flagged


def check_diffs(c, ref):
    return [f"{k}: {c.get(k)} (ours {v})" for k, v in (ref or {}).items() if k not in INFO_ONLY and c and c.get(k) != v]


def parse_queue(text):
    """Per-engine (per-GPU) queue metrics sampled every 5 s: 'epoch vllm:name{labels} value' lines."""
    if not text:
        return None
    samples = defaultdict(lambda: defaultdict(dict))   # t -> metric -> engine -> value
    for line in text.splitlines():
        m = re.match(r"^([\d.]+) vllm:([a-z_]+?)(?:_total)?\{([^}]*)\} ([-\d.e+]+)$", line)
        if not m:
            continue
        t, name, labels, v = float(m.group(1)), m.group(2), m.group(3), float(m.group(4))
        e = re.search(r'(?:engine|engine_index|dp_rank|rank)="?(\d+)', labels)
        eng = int(e.group(1)) if e else len(samples[t][name])
        samples[t][name][eng] = v
    ts = sorted(samples)
    win = [t for t in ts if sum(samples[t]["num_requests_running"].values()) >= 1000
           and sum(samples[t]["num_requests_waiting"].values()) == 0]
    if not win:
        return {"samples": len(ts), "window": None}
    engines = sorted(samples[win[0]]["num_requests_running"])
    def per(metric):
        return {e: mean(samples[t][metric].get(e) for t in win) for e in engines}
    def imbalance(metric):
        r = []
        for t in win:
            vals = [samples[t][metric].get(e) for e in engines if samples[t][metric].get(e) is not None]
            if vals and mean(vals):
                r.append(max(vals) / mean(vals))
        return statistics.median(r) if r else None
    t0, t1 = win[0], win[-1]
    def delta(metric, e):
        a, b = samples[t0][metric].get(e), samples[t1][metric].get(e)
        return b - a if a is not None and b is not None else None
    gen = {e: delta("generation_tokens", e) for e in engines}
    acc = {e: (delta("spec_decode_num_accepted_tokens", e), delta("spec_decode_num_draft_tokens", e)) for e in engines}
    last = samples[ts[-1]]
    return {
        "samples": len(ts), "window": [t0, t1], "window_s": t1 - t0, "engines": len(engines),
        "running_per_gpu": per("num_requests_running"), "kv_used_per_gpu": per("kv_cache_usage_perc"),
        "running_max_over_mean": imbalance("num_requests_running"), "kv_max_over_mean": imbalance("kv_cache_usage_perc"),
        "gen_tps_per_gpu": {e: (g / (t1 - t0) if g is not None and t1 > t0 else None) for e, g in gen.items()},
        "mtp_acceptance_per_gpu": {e: (a / d if a is not None and d else None) for e, (a, d) in acc.items()},
        "preemptions": sum(last["num_preemptions"].values()) if last.get("num_preemptions") else None,
    }


def parse_gpu_monitor(text, window):
    if not text:
        return None
    header, rows = None, []
    for line in text.splitlines():
        if line.strip().startswith("TIMESTAMP"):
            header = re.split(r"\s{2,}", line.strip())
        elif header and re.match(r"^\s*\d{9,}\s", line):
            vals = re.split(r"\s{2,}", line.strip())
            if len(vals) >= len(header) - 2:
                rows.append(dict(zip(header, vals)))
    if not rows:
        return None
    def inwin(r):
        t = first_num(r.get("TIMESTAMP"))
        return window is None or (t is not None and window[0] <= t <= window[1])
    sel = [r for r in rows if inwin(r)] or rows
    out = {}
    for col, key in [("POWER", "power_w"), ("PWR_CAP", "power_cap_w"), ("GFX_CLK", "gfx_clk_mhz"), ("MEM_CLOCK", "mem_clk_mhz"),
                     ("GPU_T", "gpu_temp_c"), ("MEM_T", "mem_temp_c"), ("GFX%", "gfx_util_pct"), ("PVIOL", "power_throttle_pct"),
                     ("TVIOL", "thermal_throttle_pct"), ("HBM_TVIOL", "hbm_thermal_throttle_pct")]:
        per = defaultdict(list)
        for r in sel:
            g, v = r.get("GPU"), first_num(r.get(col))
            if g is not None and v is not None:
                per[int(g)].append(v)
        if per:
            out[key] = {g: mean(v) for g, v in sorted(per.items())}
    out["samples"] = len(sel)
    return out


def parse_throttle(before, after):
    def blocks(text):
        d, g = defaultdict(dict), None
        for line in (text or "").splitlines():
            m = re.match(r"\s*GPU: (\d+)", line)
            if m:
                g = int(m.group(1))
            m = re.match(r"\s*([A-Z_]+_ACCUMULATED|ACCUMULATION_COUNTER): (\d+)\s*$", line)
            if m and g is not None:
                d[g][m.group(1)] = int(m.group(2))
        return d
    b, a = blocks(before), blocks(after)
    out = {}
    for g in sorted(set(a) & set(b)):
        dc = a[g].get("ACCUMULATION_COUNTER", 0) - b[g].get("ACCUMULATION_COUNTER", 0)
        if dc <= 0:
            continue
        out[g] = {k.replace("_ACCUMULATED", "").lower() + "_pct": 100 * (a[g][k] - b[g].get(k, 0)) / dc
                  for k in a[g] if k.endswith("_ACCUMULATED") and k in b[g]}
    return out or None


def parse_profile(folder, csv_out):
    files = sorted(glob.glob(str(Path(folder) / "*.pt.trace.json*")))
    if not files:
        return None
    ranks, kernels = {}, []
    for f in files:
        m = re.search(r"dp(\d+)_", Path(f).name) or re.search(r"rank(\d+)", Path(f).name)
        rank = int(m.group(1)) if m else len(ranks)
        opener = gzip.open if f.endswith(".gz") else open
        with opener(f, "rt") as fh:
            ev = json.load(fh).get("traceEvents", [])
        k = [e for e in ev if e.get("cat") == "kernel" and "dur" in e]
        # One DP sync (gloo:all_reduce, on the host) per engine step: the step count and the step time.
        sync = sorted(e["ts"] for e in ev if e.get("cat") == "user_annotation" and e.get("name") == "gloo:all_reduce")
        if not k:
            continue
        tot, per_name = defaultdict(float), defaultdict(lambda: [0, 0.0])
        for e in k:
            n = e["name"]
            cat = next((c for c, rx in CATS if re.search(rx, n, re.I)), "other")
            tot[cat] += e["dur"]
            per_name[(cat, n)][0] += 1; per_name[(cat, n)][1] += e["dur"]
        nsteps = len(sync) or 30
        iv, busy, cur = sorted((e["ts"], e["ts"] + e["dur"]) for e in k), 0.0, None   # union of kernel intervals
        for a, b in iv:
            if cur and a <= cur[1]:
                cur[1] = max(cur[1], b)
            else:
                busy += (cur[1] - cur[0]) if cur else 0; cur = [a, b]
        busy += cur[1] - cur[0]
        span = (max(b for _, b in iv) - iv[0][0]) / 1e3
        step_ms = (sync[-1] - sync[0]) / (len(sync) - 1) / 1e3 if len(sync) > 1 else span / nsteps
        ranks[rank] = {"steps": nsteps, "step_ms": step_ms, "window_ms": span,
                       "gpu_busy_pct": 100 * busy / 1e3 / span, "gpu_idle_ms_per_step": (span - busy / 1e3) / nsteps,
                       **{f"{c}_ms_per_step": tot[c] / 1e3 / nsteps for c in ("comm", "moe", "attn", "gemm", "other")},
                       "compute_ms_per_step": sum(tot[c] for c in ("moe", "attn", "gemm", "other")) / 1e3 / nsteps}
        kernels += [(rank, c, n[:200], calls, us) for (c, n), (calls, us) in per_name.items()]
    with open(csv_out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["rank", "category", "kernel", "calls", "total_us"]); w.writerows(sorted(kernels))
    fast = min(r["compute_ms_per_step"] for r in ranks.values())
    for r in ranks.values():
        r["compute_vs_fastest_pct"] = 100 * (r["compute_ms_per_step"] / fast - 1)
    keys = ["step_ms", "comm_ms_per_step", "moe_ms_per_step", "attn_ms_per_step", "gemm_ms_per_step", "other_ms_per_step",
            "compute_ms_per_step", "gpu_busy_pct", "gpu_idle_ms_per_step"]
    return {"ranks": ranks, "mean": {k: mean(r[k] for r in ranks.values()) for k in keys},
            "slowest_gpu": max(ranks, key=lambda x: ranks[x]["compute_ms_per_step"]),
            "slowest_vs_fastest_pct": max(r["compute_vs_fastest_pct"] for r in ranks.values())}


def kernel_means(csv_path):
    """Mean time per call of each kernel over all ranks: {(category, name): (us per call, total us per rank)}."""
    agg = defaultdict(lambda: [0, 0.0, set()])
    try:
        with open(csv_path) as fh:
            for r in csv.DictReader(fh):
                a = agg[(r["category"], r["kernel"])]
                a[0] += int(r["calls"]); a[1] += float(r["total_us"]); a[2].add(r["rank"])
    except OSError:
        return {}
    return {k: (v[1] / v[0], v[1] / len(v[2])) for k, v in agg.items() if v[0]}


def parse_cpu(text):
    if not text:
        return None
    la = re.search(r"load average: ([\d.]+), ([\d.]+), ([\d.]+)", text)
    nproc = next((int(l) for l in text.splitlines()[:6] if l.strip().isdigit()), None)
    def part(name, end="==="):
        return text.split(f"=== {name}")[1].split(end)[0] if f"=== {name}" in text else ""
    vm, rows = None, [l.split() for l in part("vmstat").splitlines() if l.strip()]
    hdr = next((r for r in rows if "us" in r and "st" in r), None)
    if hdr:
        data = [r for r in rows if r[0].isdigit() and len(r) == len(hdr)][1:]   # the first line averages since boot
        vm = {k: mean(float(r[hdr.index(k)]) for r in data) for k in ("us", "sy", "id", "wa", "st")} if data else None
    def top_list(chunk):
        out, seen = [], False
        for l in chunk.splitlines():
            if re.match(r"\s*PID\s+USER", l):
                seen = True; continue
            p = l.split(None, 11)
            if seen and len(p) >= 12:
                out.append({"cpu_pct": first_num(p[8]), "command": p[11][:70]})
        return out[:12]
    procs = top_list(part("processes") if "=== processes" in text else text)
    return {"load_avg_1m": float(la.group(1)) if la else None, "nproc": nproc, "vmstat_pct": vm,
            "top": procs, "threads": top_list(part("threads"))}


# ----------------------------------------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------------------------------------
def summarize(d):
    d = Path(d)
    s = {"host": d.name.split("_")[1] if d.name.startswith("diagnose_") else d.name}
    s["state"] = parse_state(read(d / "state.txt"))
    s["node_check"] = parse_node_check(read(d / "node_check.log"))
    s["rccl"] = parse_rccl(read(d / "node_check.log.rccl"))
    s["results"] = parse_results(d / "results")
    servers = read(d / "results" / "servers.json")
    if servers:
        sv = json.loads(servers)["servers"][0]
        s["launch"] = {"image_id": sv.get("image_id"), "args": [a for a in sv.get("args", []) if not a.startswith("--profiler-config")
                                                               and not a.startswith("{")],
                       "env": sorted(sv.get("env", []))}
    s["model_check"] = json.loads(read(d / "model_check.json") or "null")
    s["server"] = parse_server_log(read(d / "vllm_server.log"))
    s["server_checks"] = server_checks(read(d / "vllm_server.log"))
    s["queue"] = parse_queue(read(d / "queue_metrics.log"))
    s["gpu_monitor"] = parse_gpu_monitor(read(d / "gpu_monitor.log"), (s["queue"] or {}).get("window"))
    s["throttle_counters"] = parse_throttle(read(d / "throttle_before.txt"), read(d / "throttle_after.txt"))
    s["profiles"] = {w: parse_profile(d / "profiles" / w, d / f"kernels_{w}.csv") for w in ("high", "low")}
    s["cpu"] = parse_cpu(read(d / "cpu_top.txt"))
    pdir, runs, res = d / "previous_runs", {}, []
    for f in sorted(pdir.glob("*.log")):   # one run = run tag + timestamp, shared by its server and client logs
        m = re.match(r"(vllm_server|deepseek_r1)_(.+)_(\d{8}_\d{6})\.log$", f.name)
        if not m:
            continue
        r = runs.setdefault((m.group(3), m.group(2)), {"run": f"{m.group(2)} {m.group(3)}"})
        rec = read(pdir / f"servers_{m.group(2)}_{m.group(3)}.json")
        if rec:
            r["image_id"] = (json.loads(rec).get("servers") or [{}])[0].get("image_id")
        t = read(f) or ""
        if m.group(1) == "vllm_server":
            sv = parse_server_log(t) or {}
            r["server_type"] = "tp8" if "_tp8" in m.group(2) else "dp8"
            r["checks"] = server_checks(t)
            cur = sv.get("decode_curve") or {}
            r.update({"moe_backend": sv.get("moe_backend"), "kv_cache_tokens": sv.get("kv_cache_tokens_min"),
                      "mtp_acceptance": sv.get("mtp_acceptance"), "peak_gen_tps": sv.get("peak_gen_tps"),
                      "gen_tps_3000_4000": (cur.get("3000-4000") or {}).get("gen_tps"),
                      "gen_tps_1000_2000": (cur.get("1000-2000") or {}).get("gen_tps"), "errors": sv.get("errors") or []})
        else:   # the client's own summary: kept even after results/<tag>/ is overwritten by a rerun
            g = lambda rx: (lambda x: float(x.group(1)) if x else None)(re.search(rx, t))
            r.update({"tps": g(r"- TPS: ([\d.]+)"), "duration_s": g(r"- Duration: ([\d.]+) seconds"),
                      "accuracy": g(r"legacy_mlperf_deepseek_r1: ([\d.]+) \(unit")})
    logs = [runs[k] for k in sorted(runs)]
    for rd in sorted(p for p in pdir.glob("results/*") if p.is_dir()):
        r, acc = parse_results(rd) or {}, None
        for e in json.loads(read(rd / "accuracy_results.json") or "{}").get("accuracy_scores", []):
            if e.get("dataset_type") == "accuracy":
                acc = e.get("score")
        res.append({"tag": rd.name, "tps": r.get("throughput_tps"), "duration_s": r.get("duration_s"),
                    "output_tokens_avg": r.get("output_tokens_avg"), "accuracy": acc})
    s["previous"] = {"runs": logs, "results": res}
    kl = read(d / "kernel_log_gpu.txt")
    s["kernel_log_gpu_lines"] = kl.splitlines()[-40:] if kl else []
    return s


def fmt(v, nd=1):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:,.{nd}f}"
    return str(v)


def report(s, ref, d, refdir, ref_checks=None):
    L = []
    def h(t):
        L.append(""); L.append(t); L.append("-" * len(t))
    def row(name, a, b, higher=None, nd=1, tol=10, cmp=True):
        flag = ""
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and b:
            r = a / b
            if higher is not None and (r < 1 - tol / 100 if higher else r > 1 + tol / 100):
                flag = "   <-- worse than ours"
            L.append(f"  {name:38s} {fmt(a, nd):>14s} {fmt(b, nd):>14s} {r:8.2f}x{flag}")
        else:
            if cmp and a != b and b is not None:
                flag = "   <-- differs"
            L.append(f"  {name:38s} {fmt(a, nd):>14s} {fmt(b, nd):>14s} {'':9s}{flag}")
    L.append(f"DeepSeek-R1 diagnosis of {s['host']}, next to ours ({(ref or {}).get('host', 'no reference')})")
    L.append(f"columns: this node, ours, this/ours. Folder: {d}")

    h("1. Setup")
    st, rst = s.get("state") or {}, (ref or {}).get("state") or {}
    for k, label in [("amdgpu", "amdgpu driver"), ("os", "OS"), ("kernel", "Linux kernel"), ("cpu_model", "CPU"), ("cpus", "CPUs"),
                     ("numa_nodes", "NUMA nodes"), ("numa_balancing", "kernel.numa_balancing"), ("cpu_governor", "CPU governor"),
                     ("gpu_pci_ids", "GPU PCI IDs"), ("ifwi", "GPU IFWI"), ("pcie", "GPU PCIe link"), ("pcie_replays", "PCIe replays (all GPUs)"),
                     ("ecc_uncorrectable", "ECC uncorrectable (all GPUs)"), ("ecc_correctable", "ECC correctable (all GPUs)")]:
        row(label, st.get(k), rst.get(k))
    dp, rdp = st.get("driver_packages") or {}, rst.get("driver_packages") or {}
    for k, label in (("amdgpu-dkms", "GPU driver package (amdgpu-dkms)"), ("amdgpu-dkms-firmware", "GPU firmware package"), ("rocm-core", "host ROCm (rocm-core)")):
        row(label, dp.get(k), rdp.get(k))
    for k, label in (("power_cap", "GPU power cap"), ("vram", "GPU memory"), ("partition", "GPU partition (compute/memory)"),
                     ("xgmi_pairs", "XGMI between GPU pairs"), ("iommu", "IOMMU (kernel command line)")):
        row(label, st.get(k), rst.get(k), cmp=k != "iommu")
    row("RCCL topology file (NCCL_TOPO_FILE)", st.get("rccl_topology_file"), rst.get("rccl_topology_file"), cmp=False)
    vu, gb = st.get("vram_used_at_start_mb_max"), st.get("gfx_busy_at_start_pct_max")
    L.append(f"  {'other GPU work at start':38s} max GPU memory in use {fmt(vu, 0)} MB, max GPU activity {fmt(gb, 0)}%, "
             f"other containers: {', '.join(st.get('other_containers_at_start') or []) or 'none'}"
             + ("   <-- the GPUs were not idle" if (vu or 0) > 2048 or (gb or 0) > 5 else ""))
    fw, rfw = st.get("firmware_gpu0") or {}, rst.get("firmware_gpu0") or {}
    diff = [f"{k} {fw.get(k)} vs {rfw.get(k)}" for k in sorted(set(fw) | set(rfw)) if fw.get(k) != rfw.get(k)]
    key_fw = ", ".join(f"{k} {fw[k]}" for k in ("PLDM_BUNDLE", "PM", "PSP_SOSDRV") if k in fw) or "-"
    L.append(f"  {'GPU firmware (GPU 0)':38s} {key_fw}" + ("" if not rfw else "   (rest same as ours)" if not diff else "   <-- differs: " + "; ".join(diff)[:300]))
    links, rlinks = st.get("xgmi_links") or [], rst.get("xgmi_links") or []
    sl = sorted(set((x["bit_rate"], x["max_bw"], x["type"]) for x in links)); rsl = sorted(set((x["bit_rate"], x["max_bw"], x["type"]) for x in rlinks))
    row("XGMI links (bit rate, max bw, type)", str(sl) if sl else None, str(rsl) if rsl else None)
    la, rla = s.get("launch") or {}, (ref or {}).get("launch") or {}
    row("vLLM image digest (docker)", st.get("image_digest"), rst.get("image_digest"))
    # Docker reports the image as its config id or, with the containerd image store, as its manifest digest.
    ours_img = {x for x in (rla.get("image_id"), rst.get("image_id"), rst.get("image_digest")) if x}
    same_img = la.get("image_id") in ours_img if la.get("image_id") and ours_img else None
    row("vLLM image (this run's server)", None if same_img is None else ("same as ours" if same_img else la["image_id"][:19]),
        None if same_img is None else "same as ours")
    mc, rmc = s.get("model_check") or {}, (ref or {}).get("model_check") or {}
    def mtext(m):
        return (f"{m.get('matching')} of {m.get('files')} files match ({m.get('by_sha256')} sha256, {m.get('by_git_hash')} git hash)"
                if m else None)
    row("model files vs Hugging Face 56d4cbbb", mtext(mc), mtext(rmc))
    for k in ("missing", "size_differs", "content_differs"):
        if mc.get(k):
            L.append(f"  {'  model files, ' + k.replace('_', ' '):38s} {', '.join(mc[k][:12])}   <-- not the published model")
    if mc.get("error"):
        L.append(f"  {'  model check':38s} {mc['error']}")
    if mc.get("extra_files"):
        L.append(f"  {'  extra files in the model folder':38s} {len(mc['extra_files'])} (not read by vLLM), e.g. {', '.join(mc['extra_files'][:3])}")
    for key, label in (("args", "vLLM arguments"), ("env", "server environment")):
        a, b = la.get(key), rla.get(key)
        if a is None:
            L.append(f"  {label:38s} -")
        elif b is None or a == b:
            L.append(f"  {label:38s} {'same as ours' if b is not None else ' '.join(a)}")
        else:
            L.append(f"  {label:38s} extra {[x for x in a if x not in b]}, missing {[x for x in b if x not in a]}   <-- differs")

    h("2. Node check (synthetic, all 8 GPUs; 'speed vs ours' as measured against our node)")
    nc = (s.get("node_check") or {}).get("tests") or {}
    for name, r in nc.items():
        L.append(f"  {name:38s} {r['median']:>10.1f} {r['unit']:8s} slowest-fastest GPU {r['slowest']:.1f}-{r['fastest']:.1f}   "
                 f"speed {r['speed_pct']}%{'   <-- slower than ours' if r['speed_pct'] < 85 else ''}")
    L.append(f"  RCCL transports: {(s.get('node_check') or {}).get('rccl_transports') or '-'} (ours: {((ref or {}).get('node_check') or {}).get('rccl_transports') or 'P2P/IPC only'})")
    rc = s.get("rccl") or {}
    if rc:
        bad = (rc.get("link_gbps") or 0) > 100 or (rc.get("channels") or 0) < 32
        L.append(f"  RCCL topology: link speed per GPU pair {fmt(rc.get('link_gbps'), 0)} GB/s, {rc.get('channels')} channels"
                 f"{', from NCCL_TOPO_FILE' if rc.get('topology_file') else ''} (ours: 48 GB/s, 56 channels)"
                 + ("   <-- RCCL misreads the GPU links: run scripts/fix_rccl_topology.sh" if bad else ""))

    h("3. Offline run (performance only, profiler on)")
    rs, rrs = s.get("results") or {}, (ref or {}).get("results") or {}
    sv, rsv = s.get("server") or {}, (ref or {}).get("server") or {}
    row("throughput (tokens/s)", rs.get("throughput_tps"), rrs.get("throughput_tps"), True, 0)
    row("duration (s)", rs.get("duration_s"), rrs.get("duration_s"), False, 0)
    row("requests completed / failed", f"{rs.get('completed')} / {rs.get('failed')}" if rs else None, f"{rrs.get('completed')} / {rrs.get('failed')}" if rrs else None)
    row("output tokens, total", rs.get("output_tokens_total"), rrs.get("output_tokens_total"), None, 0)
    row("output tokens, mean per request", rs.get("output_tokens_avg"), rrs.get("output_tokens_avg"), None, 0)
    row("median TPOT (ms)", rs.get("median_tpot_ms"), rrs.get("median_tpot_ms"), False)
    row("median TTFT (s)", rs.get("median_ttft_s"), rrs.get("median_ttft_s"), False)
    row("KV cache tokens per GPU (min)", sv.get("kv_cache_tokens_min"), rsv.get("kv_cache_tokens_min"), True, 0)
    row("MTP acceptance", sv.get("mtp_acceptance"), rsv.get("mtp_acceptance"), True, 3, 3)
    row("peak generation (tokens/s)", sv.get("peak_gen_tps"), rsv.get("peak_gen_tps"), True, 0)
    row("peak running / peak KV used %", f"{sv.get('peak_running')} / {sv.get('peak_kv_used_pct')}" if sv else None,
        f"{rsv.get('peak_running')} / {rsv.get('peak_kv_used_pct')}" if rsv else None, cmp=False)
    row("preemption log lines", sv.get("preemption_lines"), rsv.get("preemption_lines"))
    row("engine init / compile / graph capture (s)", f"{fmt(sv.get('init_engine_s'),0)} / {fmt(sv.get('compilation_s'),0)} / {fmt(sv.get('graph_capture_s'),0)}" if sv else None,
        f"{fmt(rsv.get('init_engine_s'),0)} / {fmt(rsv.get('compilation_s'),0)} / {fmt(rsv.get('graph_capture_s'),0)}" if rsv else None, cmp=False)
    row("MoE backend (server log)", sv.get("moe_backend"), rsv.get("moe_backend"))
    for k, v in (sv.get("checks") or {}).items():
        row(f"server log: {k}", "yes" if v else "NO", "yes" if (rsv.get("checks") or {}).get(k) else ("NO" if rsv else None))
    for e in sv.get("errors") or []:
        L.append(f"  server log error: {e}")

    h("3b. Optimizations in effect, from the server log (our run of the same server type: dp8)")
    sc, rsc = s.get("server_checks") or {}, (ref_checks or {}).get("dp8") or {}
    for k in sc:
        a, b = sc.get(k), rsc.get(k)
        flag = "   <-- differs" if b is not None and a != b and k not in INFO_ONLY else ""
        L.append(f"  {k:44s} {str(a):>28s} {str(b if b is not None else '-'):>28s}{flag}")

    h("4. Generation speed at the same load (decode only, from the server's 10 s stats)")
    L.append(f"  {'running requests':38s} {'this (tok/s)':>14s} {'ours (tok/s)':>14s} {'ratio':>9s}")
    cur, rcur = sv.get("decode_curve") or {}, rsv.get("decode_curve") or {}
    for lo, hi in BUCKETS:
        key = f"{lo}-{hi if hi < 99999 else ''}"
        if key in cur or key in rcur:
            row(f"{lo:,} to {hi:,}" if hi < 99999 else f"{lo:,} and more", (cur.get(key) or {}).get("gen_tps"), (rcur.get(key) or {}).get("gen_tps"), True, 0)

    h("5. Each GPU's queue while 1,000+ requests run (an uneven load makes every step wait for the busiest GPU)")
    q, rq = s.get("queue") or {}, (ref or {}).get("queue") or {}
    row("busiest GPU / mean, running requests", q.get("running_max_over_mean"), rq.get("running_max_over_mean"), False, 2, 5)
    row("busiest GPU / mean, KV cache used", q.get("kv_max_over_mean"), rq.get("kv_max_over_mean"), False, 2, 5)
    row("preemptions", q.get("preemptions"), rq.get("preemptions"))
    if q.get("running_per_gpu"):
        L.append(f"  {'GPU':>5s} {'running':>9s} {'KV used':>9s} {'tokens/s':>10s} {'MTP acc.':>9s}")
        for e in sorted(q["running_per_gpu"], key=int):
            L.append(f"  {int(e):5d} {fmt(q['running_per_gpu'].get(e),0):>9s} {fmt((q['kv_used_per_gpu'].get(e) or 0)*100,1):>8s}% "
                     f"{fmt(q['gen_tps_per_gpu'].get(e),0):>10s} {fmt(q['mtp_acceptance_per_gpu'].get(e),3):>9s}")

    h("6. Each GPU's power, clocks and temperatures in the same window (mean)")
    gm, rgm = s.get("gpu_monitor") or {}, (ref or {}).get("gpu_monitor") or {}
    cols = [("power_w", "power W"), ("gfx_clk_mhz", "GFX MHz"), ("mem_clk_mhz", "mem MHz"), ("gpu_temp_c", "GPU C"), ("mem_temp_c", "HBM C"),
            ("gfx_util_pct", "GFX %"), ("power_throttle_pct", "pwr thr %"), ("thermal_throttle_pct", "thm thr %")]
    if gm:
        L.append("  " + f"{'GPU':>5s}" + "".join(f"{c[1]:>11s}" for c in cols))
        for gpu in sorted({int(x) for c, _ in cols for x in (gm.get(c) or {})}):
            L.append("  " + f"{gpu:5d}" + "".join(f"{fmt(_lookup(gm.get(c), gpu), 0):>11s}" for c, _ in cols))
        L.append("  " + f"{'mean':>5s}" + "".join(f"{fmt(mean((gm.get(c) or {}).values()), 0):>11s}" for c, _ in cols))
        if rgm:
            L.append("  " + f"{'ours':>5s}" + "".join(f"{fmt(mean((rgm.get(c) or {}).values()), 0):>11s}" for c, _ in cols))
    else:
        L.append("  (no GPU monitor data)")
    tc, rtc = s.get("throttle_counters") or {}, (ref or {}).get("throttle_counters") or {}
    if tc:
        keys = sorted({k for v in tc.values() for k in v})
        L.append("  throttle counters over the whole run, % of time per GPU: " + ", ".join(
            f"{k.replace('_pct', '')} {fmt(min(v.get(k, 0) for v in tc.values()), 1)}-{fmt(max(v.get(k, 0) for v in tc.values()), 1)}" for k in keys))
        if rtc:
            L.append("  ours: " + ", ".join(f"{k.replace('_pct', '')} {fmt(min(v.get(k, 0) for v in rtc.values()), 1)}-{fmt(max(v.get(k, 0) for v in rtc.values()), 1)}" for k in keys))

    for w, label in (("high", "high load (about 3,500 running)"), ("low", "low load (about 1,000 running)")):
        h(f"7{'a' if w == 'high' else 'b'}. Kernel profile at {label}: 30 steps, all 8 GPUs (kernels on 2 streams overlap, so parts can add up to more than a step)")
        p, rp = (s.get("profiles") or {}).get(w), ((ref or {}).get("profiles") or {}).get(w)
        if not p:
            L.append("  (no profile)"); continue
        for k, label2 in [("step_ms", "step time (ms)"), ("comm_ms_per_step", "all-gather/reduce-scatter (ms/step)"), ("moe_ms_per_step", "MoE (ms/step)"),
                          ("gemm_ms_per_step", "dense GEMM (ms/step)"), ("attn_ms_per_step", "attention (ms/step)"), ("other_ms_per_step", "other kernels (ms/step)"),
                          ("gpu_idle_ms_per_step", "GPU idle, waiting on host (ms/step)")]:
            row(label2, p["mean"].get(k), (rp or {}).get("mean", {}).get(k), False, 1)
        row("slowest GPU vs fastest, compute (%)", p.get("slowest_vs_fastest_pct"), (rp or {}).get("slowest_vs_fastest_pct"), False, 1, 50)
        row("GPU busy (% of the profiled window)", p["mean"].get("gpu_busy_pct"), (rp or {}).get("mean", {}).get("gpu_busy_pct"), True, 1, 5)
        L.append(f"  {'GPU':>5s} {'step ms':>9s} {'compute ms':>11s} {'vs fastest':>11s} {'collectives ms':>15s} {'idle ms':>9s}   (per step)")
        for r in sorted(p["ranks"], key=int):
            x = p["ranks"][r]
            L.append(f"  {int(r):5d} {x['step_ms']:9.1f} {x['compute_ms_per_step']:11.1f} {x['compute_vs_fastest_pct']:10.1f}% "
                     f"{x['comm_ms_per_step']:15.1f} {x.get('gpu_idle_ms_per_step', 0):9.1f}")
        km, rkm = kernel_means(d / f"kernels_{w}.csv"), kernel_means(Path(refdir) / f"kernels_{w}.csv") if refdir else {}
        if km and rkm:
            L.append(f"  our 15 largest kernels, time per call: this node vs ours")
            top = sorted(rkm, key=lambda k: -rkm[k][1])[:15]
            for k in top:
                if k in km:
                    a, b = km[k][0], rkm[k][0]
                    L.append(f"    {k[0]:5s} {a:9.1f} us vs {b:9.1f} us  {a / b:5.2f}x{'  <--' if a / b > 1.1 else ''}  {k[1][:70]}")

    h("8. Kernel log (GPU, XGMI, PCIe AER, RAS, faults, resets) during the run")
    kl = s.get("kernel_log_gpu_lines") or []
    L.extend(f"  {l[:200]}" for l in kl[-20:]) if kl else L.append("  (none)")

    h("9. CPU at high load")
    c, rc = s.get("cpu") or {}, (ref or {}).get("cpu") or {}
    row("CPUs (nproc)", c.get("nproc"), rc.get("nproc"))
    row("load average, 1 min", c.get("load_avg_1m"), rc.get("load_avg_1m"), cmp=False)
    vm, rvm = c.get("vmstat_pct") or {}, rc.get("vmstat_pct") or {}
    for k, label in (("st", "CPU stolen by the hypervisor (%)"), ("us", "CPU user (%)"), ("sy", "CPU system (%)"), ("id", "CPU idle (%)")):
        row(label, vm.get(k), rvm.get(k), cmp=False)
    L.append("  busiest processes:")
    for p in (c.get("top") or [])[:8]:
        L.append(f"  {fmt(p['cpu_pct'], 0):>6s}% {p['command']}")
    L.append("  busiest threads (a thread near 100% is a CPU bottleneck):")
    for p in (c.get("threads") or [])[:10]:
        L.append(f"  {fmt(p['cpu_pct'], 0):>6s}% {p['command']}")

    h("10. Earlier runs of the guide in this folder (previous_runs/)")
    pv = s.get("previous") or {}
    if pv.get("runs"):
        L.append(f"  {'run (point, date_time)':33s} {'MoE':>7s} {'KV tokens':>10s} {'MTP acc.':>8s} {'gen tok/s at 3-4k / 1-2k run.':>30s} "
                 f"{'tokens/s':>9s} {'dur. s':>7s} {'acc.':>6s} {'err':>4s}")
        for x in pv["runs"]:
            L.append(f"  {x['run'][:33]:33s} {str(x.get('moe_backend') or '-')[:7]:>7s} {fmt(x.get('kv_cache_tokens'), 0):>10s} "
                     f"{fmt(x.get('mtp_acceptance'), 3):>8s} {fmt(x.get('gen_tps_3000_4000'), 0) + ' / ' + fmt(x.get('gen_tps_1000_2000'), 0):>30s} "
                     f"{fmt(x.get('tps'), 0):>9s} {fmt(x.get('duration_s'), 0):>7s} {fmt(x.get('accuracy'), 2):>6s} {len(x.get('errors') or []):4d}")
    for x in pv.get("runs") or []:
        if x.get("checks") is not None:
            diffs = check_diffs(x["checks"], (ref_checks or {}).get(x.get("server_type", "dp8")))
            ours_img = {y for y in (rla.get("image_id"), rst.get("image_id"), rst.get("image_digest")) if y}
            if x.get("image_id") and ours_img and x["image_id"] not in ours_img:
                diffs.insert(0, f"vLLM image {x['image_id'][:19]} (ours {rla['image_id'][:19]})")
            L.append(f"  {x['run'][:33]:33s} optimizations: " + ("same as ours" if not diffs else "DIFFER: " + "; ".join(diffs)))
    for x in pv.get("results") or []:
        L.append(f"  latest results/{x['tag']:24s} {fmt(x['tps'], 0):>8s} tokens/s  {fmt(x['duration_s'], 0):>6s} s  accuracy {fmt(x['accuracy'], 2)}")
    if not pv.get("runs") and not pv.get("results"):
        L.append("  (none found: if earlier runs were in another folder, send their logs/vllm_server_*.log and results/ separately)")
    return "\n".join(L) + "\n"


def _get(dct, ks):
    for k in ks:
        dct = (dct or {}).get(k)
    return dct


def _lookup(d, gpu):
    if not d:
        return None
    return d.get(gpu, d.get(str(gpu)))


def main():
    d = Path(sys.argv[1])
    setups = Path(__file__).resolve().parent.parent
    refdir = Path(sys.argv[2]) if len(sys.argv) > 2 else setups / "diagnose_reference" / "mi300x-02"
    refdir = refdir.parent if refdir and refdir.name == "summary.json" else refdir
    s = summarize(d)
    (d / "summary.json").write_text(json.dumps(s, indent=1, default=str))
    ref = json.loads(read(Path(refdir) / "summary.json")) if refdir and read(Path(refdir) / "summary.json") else None
    if ref and ref.get("host") == s.get("host") and Path(refdir).resolve() == d.resolve():
        ref = None
    ref_checks = json.loads(read(Path(refdir) / "server_checks.json") or "null") if refdir else None
    text = report(s, ref, d, refdir, ref_checks)
    (d / "summary.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
