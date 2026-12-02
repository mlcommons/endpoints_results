#!/usr/bin/env python3
"""Submission checks for the MI300X DeepSeek-V4.1-Flash points (mirrors .claude/commands/verify-submission.md).
Usage: scripts/verify_submission.py [RUNS_DIR]   (default /mnt/llm_data/krai/mlperf/submission/runs). Prints READY / NOT READY."""
import glob, hashlib, json, os, re, subprocess, sys
import yaml
from datetime import datetime, timezone
RUNS = sys.argv[1] if len(sys.argv) > 1 else "/mnt/llm_data/krai/mlperf/submission/runs"
REQ = ["point.yaml", "system_desc.json", "system_power.json", "config.yaml", "report.txt", "scores.json", "sample_idx_map.json",
       "performance/result_summary.json", "metrics/final_snapshot.json", "accuracy/accuracy_results.json",
       "server_configs/server_config_resolved.yaml", "server_configs/bench_config_resolved.yaml", "server_configs/net_baseline_s.txt",
       "server_configs/provenance.txt", "server_configs/README.md"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import regions as RG   # §5.4/§5.5 bands, mirrored exactly from the official checker (scripts/regions.py)
fails = 0; warns = 0
def warn(msg):
    global warns
    print("WARN " + msg); warns += 1
def chk(ok, msg):
    global fails
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok: fails += 1
dirs = sorted(glob.glob(os.path.join(RUNS, "deepseek-v4_1-flash_C*")), key=lambda d: int(d.rsplit("_C", 1)[1]))
chk(len(dirs) >= 7, f"{len(dirs)} points found (>= 7 required: 1 + 3 + 3 regions)")
cs = {int(d.rsplit("_C", 1)[1]) for d in dirs}
CMAX = max(cs) if cs else 0  # RB-7: max_supported_concurrency must equal the highest submitted point
# RB-16: regions and the four accuracy (SWE-bench) points are DERIVED, never hard-coded: C_min = min(lowest point, 32),
# bands from §5.5; each of the four bands holds exactly one SWE-bench point (§4.3 exactly N = 4) and no other point has one.
SWE_POINTS = {int(d.rsplit("_C", 1)[1]) for d in dirs if os.path.exists(os.path.join(d, "swe_bench_results.json"))}
try:
    BANDS = RG.compute_regions(CMAX, RG.derive_c_min(cs)) if cs else None
except ValueError as e:
    BANDS = None; chk(False, f"region computation (C_max {CMAX}): {e}")
if BANDS:
    print("INFO regions: " + ", ".join(f"{k} {lo}-{hi}" for k, (lo, hi) in BANDS.items()))
    per_band = {b: sorted(c for c in SWE_POINTS if RG.band_of(c, BANDS) == b) for b in RG.BANDS}
    chk(len(SWE_POINTS) == 4 and all(len(v) == 1 for v in per_band.values()), f"exactly one SWE-bench point in each mandatory band {per_band}")
    for b in RG.BANDS:
        lo, hi = BANDS[b]; chk(any(lo <= c <= hi for c in cs), f"{b} region {lo}-{hi} covered by a point")
PER_POINT_FIELDS = {"tps_utilization", "tensor_parallel", "pipeline_parallel", "expert_parallel", "data_parallel",
                    "disaggregated", "batch", "config_summary", "config_summary_notes"}
sysh = set(); cohorts = set(); swe = []; images = set()
for d in dirs:
    C = int(d.rsplit("_C", 1)[1]); tag = f"C{C}"
    for f in REQ: chk(os.path.exists(os.path.join(d, f)), f"{tag}: {f} present")
    chk(bool(glob.glob(os.path.join(d, "server_configs", "model_server*.log"))), f"{tag}: server log present")
    for f in ("system_desc.json", "system_power.json"):
        p = os.path.join(d, f)
        if not os.path.exists(p): continue
        if f == "system_desc.json":
            sd = json.load(open(p))
            # shared part must match across points; these fields may differ (PRISM checker _PER_POINT_SYSTEM_DESC_FIELDS)
            shared = {k: v for k, v in sd.items() if k not in PER_POINT_FIELDS}
            sysh.add((f, hashlib.sha256(json.dumps(shared, sort_keys=True).encode()).hexdigest()))
            par = {k: sd.get(k) for k in ("tensor_parallel", "pipeline_parallel", "expert_parallel", "data_parallel")}
            ok = all(isinstance(v, int) and v >= 1 for v in par.values())
            chk(ok, f"{tag}: parallelism declared {par}")
            if ok:  # §4.5.3: A_replica = TP x PP x EP; DP = floor(A_provisioned / A_replica) with 8 GPUs
                a_rep = par["tensor_parallel"] * par["pipeline_parallel"] * par["expert_parallel"]
                chk(par["data_parallel"] == 8 // a_rep, f"{tag}: maximal engagement DP {par['data_parallel']} == floor(8 / A_replica {a_rep})")
        else:
            sysh.add((f, hashlib.sha256(open(p, "rb").read()).hexdigest()))
    # RB-1: server_config_resolved.yaml lists effective values only (no duplicate keys) and they match what vLLM logged
    rcp = os.path.join(d, "server_configs", "server_config_resolved.yaml"); reps = []
    if os.path.exists(rcp):
        txt = open(rcp).read(); dups = []
        for blk in re.split(r"\n- replica: ", txt)[1:]:
            keys = re.findall(r"^    ([^:#][^:]*):", blk.split("  vllm_args:", 1)[-1], re.M)
            dups += [k for k in set(keys) if keys.count(k) > 1]
        chk(not dups, f"{tag}: server_config_resolved.yaml has one value per flag (duplicates: {sorted(set(dups)) or 'none'})")
        reps = (yaml.safe_load(txt) or {}).get("replicas", [])
        logs = sorted(glob.glob(os.path.join(d, "server_configs", "model_server*.log")))
        for i, rep in enumerate(reps):
            va = {k: str(v).strip("'") for k, v in (rep.get("vllm_args") or {}).items()}
            if i >= len(logs): chk(False, f"{tag}: replica {i} has a server log"); continue
            nd = next((l for l in open(logs[i], errors="replace") if "non-default args:" in l), "")
            got = {k: m.group(1) for k, pat in (("tensor-parallel-size", r"'tensor_parallel_size': (\d+)"), ("gpu-memory-utilization", r"'gpu_memory_utilization': ([0-9.]+)"),
                                                 ("max-num-seqs", r"'max_num_seqs': (\d+)"), ("compilation-config", r"CUDAGraphMode\.([A-Z_]+)")) if (m := re.search(pat, nd))}
            exp = {"tensor-parallel-size": va.get("tensor-parallel-size", "1"), "gpu-memory-utilization": va.get("gpu-memory-utilization"),
                   "max-num-seqs": va.get("max-num-seqs"), "compilation-config": (json.loads(va["compilation-config"]).get("cudagraph_mode") if va.get("compilation-config") else None)}
            bad = {k: (exp[k], got[k]) for k in got if exp.get(k) is not None and str(exp[k]) != got[k]}
            if not nd: chk(False, f"{tag}: replica {i} log has no startup section ('non-default args'): launch settings cannot be confirmed from the log (log starts mid-run)")
            else: chk(not bad, f"{tag}: replica {i} resolved config matches its log's non-default args {bad or ''}".rstrip())
    # RB-2: system_desc.json per-point fields describe this point's own deployment
    sdp = os.path.join(d, "system_desc.json")
    if os.path.exists(sdp) and reps:
        sd = json.load(open(sdp)); va0 = {k: str(v).strip("'") for k, v in (reps[0].get("vllm_args") or {}).items()}
        chk(sd.get("tensor_parallel") == int(va0.get("tensor-parallel-size", 1)) and sd.get("data_parallel") == len(reps) and sd.get("batch") == int(va0.get("max-num-seqs", 0)),
            f"{tag}: system_desc TP{sd.get('tensor_parallel')} DP{sd.get('data_parallel')} batch {sd.get('batch')} == launch record TP{va0.get('tensor-parallel-size')} x {len(reps)} replicas, max-num-seqs {va0.get('max-num-seqs')}")
        chk(sd.get("max_supported_concurrency") == CMAX, f"{tag}: system_desc max_supported_concurrency {sd.get('max_supported_concurrency')} == {CMAX}")
    # RB-3: zero failed samples (one failed turn aborts its whole conversation and makes OSL partial)
    rp = os.path.join(d, "report.txt")
    if os.path.exists(rp):
        m = re.search(r"^Total samples failed: (\d+)", open(rp).read(), re.M); chk(m is not None and m.group(1) == "0", f"{tag}: Total samples failed {m.group(1) if m else '?'} == 0")
    # RB-4: every routed request returned 200 (router log, where shipped)
    rl = [f for f in glob.glob(os.path.join(d, "server_configs", "*router*.log")) if not f.endswith("_error.log")]
    if rl:
        st, other = {}, {}   # benchmark requests carry X-Session-ID; sessionless ones are SWE-bench agents or outside traffic
        for f in rl:
            for line in open(f, errors="replace"):
                t = line.split()
                if len(t) >= 4 and t[0].replace(".", "").isdigit():
                    bucket = st if t[1] != "-" else other; bucket[t[3]] = bucket.get(t[3], 0) + 1
        chk(set(st) <= {"200", "499"}, f"{tag}: benchmark (session) requests all 200 {st} (499 = client closed)")
        bad = {k: v for k, v in other.items() if k not in ("200", "499")}
        if bad:
            notes = open(os.path.join(os.path.dirname(RUNS.rstrip("/")), "shared", "docs", "reviewer_notes.md"), errors="replace").read() if os.path.exists(os.path.join(os.path.dirname(RUNS.rstrip("/")), "shared", "docs", "reviewer_notes.md")) else ""
            chk("non-benchmark" in notes, f"{tag}: sessionless non-200 requests {bad} disclosed in reviewer_notes.md ('non-benchmark')")
    else:
        warn(f"{tag}: no router request log in server_configs (status check skipped)")
    # RB-5: every point ran the frozen image named in shared/src/.../docker/frozen.lock
    pv = os.path.join(d, "server_configs", "provenance.txt")
    if os.path.exists(pv): images.add(re.search(r"^image: (\S+)", open(pv).read(), re.M).group(1) if re.search(r"^image: (\S+)", open(pv).read(), re.M) else "?")
    p = yaml.safe_load(open(os.path.join(d, "point.yaml"))) if os.path.exists(os.path.join(d, "point.yaml")) else {}
    ai = p.get("runtime_settings", {}).get("agentic_inference", {}); rt = p.get("runtime_settings", {}).get("runtime", {})
    chk(ai.get("enable_salt") is True and ai.get("inject_tool_delay") is True and ai.get("stop_issuing_on_first_user_complete") is False, f"{tag}: point.yaml agentic flags")
    chk(isinstance(ai.get("num_trajectories_to_issue"), int) and ai["num_trajectories_to_issue"] > 0 and ai["num_trajectories_to_issue"] % 613 == 0, f"{tag}: trajectories {ai.get('num_trajectories_to_issue')} multiple of 613")
    exp_region = RG.label(C, BANDS, C in SWE_POINTS) if BANDS else None
    chk(p.get("concurrency") == C and p.get("region") == exp_region, f"{tag}: concurrency/region {p.get('region')} (expected {exp_region})")
    chk(p.get("runtime_settings", {}).get("min_duration_ms") == (600000 if C <= 32 else 2400000), f"{tag}: min_duration_ms")
    chk((rt.get("scheduler_rng_seed"), rt.get("sample_index_rng_seed"), rt.get("model_seed")) == (10487924139932647040, 586478644936801402, 9315206023656308754) and p.get("seed_set") == "A", f"{tag}: seed set A")
    chk(p.get("model_name") == "deepseek-v4_1-flash" and p.get("model_precision") == "MXFP4" and p.get("division") == "Standardized" and p.get("max_supported_concurrency") == CMAX, f"{tag}: model/division fields")
    chk(p.get("checkpoint", {}).get("revision") == "dba1be0a40aa45a94ad051997016db3960a90277", f"{tag}: checkpoint revision")
    sd = p.get("speculative_decoding", {}).get("configuration", {})
    chk(p.get("speculative_decoding", {}).get("algorithm") == "dspark" and sd.get("num_speculative_tokens") == 5 and sd.get("enable_adaptive_verification") is False, f"{tag}: DSpark block")
    chk(bool(re.match(r"^\d{4}-\d{2}-C[01]$", str(p.get("target_cohort", "")))), f"{tag}: target_cohort {p.get('target_cohort')}"); cohorts.add(str(p.get("target_cohort")))
    w = p.get("warmup", {}); chk(all(k in w for k in ("logs_retained", "link_logs", "initialization_steps")) and "{{" not in json.dumps(p), f"{tag}: warmup block + no unfilled placeholders")
    # RB-17 (rules §6.3): every request before TEST_STARTED is warmup; the declared counts must match the retained request log
    wl = os.path.join(d, str(w.get("link_logs", "")))
    if w.get("requests_issued") and os.path.isfile(wl):
        wrows = [json.loads(l) for l in open(wl) if l.strip()]
        chk(len(wrows) == w["requests_issued"] and sum(r.get("status") == "ok" for r in wrows) == w.get("requests_completed") and w.get("logs_retained") is True
            and "performance" not in str(w.get("data_source", "")).replace("performance or accuracy dataset", ""),
            f"{tag}: RB-17 warmup declared {w.get('requests_issued')}/{w.get('requests_completed')} = log {len(wrows)}/{sum(r.get('status') == 'ok' for r in wrows)}")
        # §6.3.3 duration_s = first warmup request -> TEST_STARTED; the first benchmark request in the router log follows
        # TEST_STARTED by milliseconds (nginx: $msec - $request_time; haproxy: %Ts, whole seconds), so it bounds the duration
        w0 = min(datetime.strptime(r["start_utc"], "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=timezone.utc).timestamp() for r in wrows)
        b0 = []
        for f in rl:
            for line in open(f, errors="replace"):
                t = line.split()
                if len(t) >= 5 and t[0].replace(".", "").isdigit() and t[1] != "-" and not t[1].startswith("warmup-"):
                    b0.append(float(t[0]) if "haproxy" in os.path.basename(f) else float(t[0]) - float(t[4]))
        if b0:
            meas = min(b0) - w0
            chk(isinstance(w.get("duration_s"), (int, float)) and abs(w["duration_s"] - meas) <= 2,
                f"{tag}: RB-17 warmup duration_s {w.get('duration_s')} = first warmup request -> first benchmark request {meas:.1f} s (router log, +-2 s)")
        else:
            warn(f"{tag}: no benchmark request in a router log; warmup duration_s {w.get('duration_s')} not cross-checked")
    else:
        chk(False, f"{tag}: RB-17 warmup request log {w.get('link_logs')} present with requests_issued > 0 (preflight always sends warm requests)")
    chk(all(".." not in str(p.get(k, "")) for k in ("shared_src", "shared_docs")) and p.get("shared_src") and p.get("shared_docs"), f"{tag}: shared_src/shared_docs")
    cfgp = os.path.join(d, "config.yaml")
    if os.path.exists(cfgp):
        cfg = yaml.safe_load(open(cfgp)); mp = cfg.get("model_params", {}); ck = mp.get("chat_template_kwargs", {})
        chk(mp.get("temperature") == 1.0 and mp.get("top_k") == 0 and mp.get("top_p") == 0.95 and mp.get("max_new_tokens") == 8192 and str(mp.get("streaming")) == "on" and ck.get("thinking") is True and ck.get("reasoning_effort") == "max", f"{tag}: config.yaml sampling params")
        chk(cfg.get("submission_ref", {}).get("ruleset") == "mlperf-endpoints-v1.0-2026-10-C1-A", f"{tag}: ruleset")
    rs = os.path.join(d, "performance", "result_summary.json")
    if os.path.exists(rs):
        r = json.load(open(rs)); dur = (r.get("duration_ns") or 0) / 1e9
        chk(dur >= (600 if C <= 32 else 2400), f"{tag}: perf duration {dur:.0f} s >= minimum")
        o = (r.get("output_sequence_lengths_full_run") or {})
        osl = ((o.get("output_sequence_lengths") or {}).get("avg")); valid = osl is not None and not o.get("partial") and (o.get("n_turns_counted") or 1) > 0
        chk(valid and 793 <= osl <= 970, f"{tag}: OSL per-turn mean {osl} in 793..970 (valid={valid})")
    sc = os.path.join(d, "scores.json")
    if os.path.exists(sc): s = json.load(open(sc)).get("score"); chk(s is not None and s >= 0.5236, f"{tag}: inline accuracy {s} >= 0.5236")
    if C in SWE_POINTS:
        sw = os.path.join(d, "swe_bench_results.json"); chk(os.path.exists(sw), f"{tag}: swe_bench_results.json present (mandatory point)")
        m = re.search(r"swe_bench: ([0-9.]+)", open(os.path.join(d, "report.txt")).read()) if os.path.exists(os.path.join(d, "report.txt")) else None
        if m:
            swe.append(float(m.group(1)))
            if float(m.group(1)) < 0.964: warn(f"{tag}: SWE-bench {m.group(1)} below 0.964 at this point (allowed: §4.3 gates only the mean of the four)")
            else: print(f"PASS {tag}: SWE-bench {m.group(1)}")
chk(len({h for f, h in sysh if f == "system_desc.json"}) <= 1 and len({h for f, h in sysh if f == "system_power.json"}) <= 1, "system_desc.json shared fields identical across points (per-point: parallelism, batch, config_summary[_notes]); system_power.json byte-identical")
chk(len(cohorts) == 1, f"target_cohort identical across points ({cohorts})")
if swe: chk(len(swe) == 4 and sum(swe) / len(swe) >= 0.964, f"SWE-bench mean over region points {sum(swe)/len(swe):.4f} >= 0.964 ({len(swe)} points)")
shared = os.path.join(os.path.dirname(RUNS.rstrip("/")), "shared")
impls = sorted(x for x in os.listdir(os.path.join(shared, "src")) if os.path.isdir(os.path.join(shared, "src", x))) if os.path.isdir(os.path.join(shared, "src")) else []
chk(len(impls) >= 1, f"shared/src holds an implementation folder ({impls})")
IMPL = impls[0] if impls else "mi300x_vllm"
STOCK = not os.path.exists(os.path.join(shared, "src", IMPL, "docker", "frozen.lock"))   # stock image: no patches, no frozen build
for f in (f"src/{IMPL}/README.md",) + (() if STOCK else (f"src/{IMPL}/docker/Dockerfile",)) + ("docs/software_disclosure.md", "docs/reviewer_notes.md", "docs/network_topology.md"):
    chk(os.path.exists(os.path.join(shared, f)), f"shared/{f} present")
    if f.endswith(".md") and os.path.exists(os.path.join(shared, f)):
        chk("@@" not in open(os.path.join(shared, f)).read(), f"shared/{f} has no unfilled @@placeholder@@")
# RB-5/6: shared source carries exactly the frozen image's patch set, clean, each with a public PR named in the disclosure
src = os.path.join(shared, "src", IMPL); fl = os.path.join(src, "docker", "frozen.lock")
if os.path.exists(fl):
    lock = dict(re.findall(r"^(\w+): (\S+)", open(fl).read(), re.M)); ids = lock.get("patches", "").split(",")
    chk(images == {lock.get("tag")}, f"every point ran the frozen image {lock.get('tag')} (provenance: {sorted(images)})")
    pdirs = sorted(x for x in os.listdir(os.path.join(src, "patches")) if os.path.isdir(os.path.join(src, "patches", x)))
    chk(pdirs == sorted(ids), f"shared patches == frozen.lock set {ids} (found {pdirs})")
    man = [l.strip() for l in open(os.path.join(src, "patches", "MANIFEST")) if l.strip() and not l.startswith("#")] if os.path.exists(os.path.join(src, "patches", "MANIFEST")) else []
    chk(man == ids, f"shared patches/MANIFEST lists the frozen set in image order")
    disc = open(os.path.join(shared, "docs", "software_disclosure.md")).read() if os.path.exists(os.path.join(shared, "docs", "software_disclosure.md")) else ""
    for pid in ids:
        meta = open(os.path.join(src, "patches", pid, "META.yaml")).read() if os.path.exists(os.path.join(src, "patches", pid, "META.yaml")) else ""
        urls = re.findall(r"https://github\.com/[\w.-]+/[\w.-]+/pull/\d+", re.search(r"^  pr: (.*)$", meta, re.M).group(1) if re.search(r"^  pr: (.*)$", meta, re.M) else "")
        chk(bool(urls) and all(u in disc for u in urls), f"patch {pid}: public PR {urls or 'MISSING'} named in software_disclosure.md")
else:   # stock-image tree: every point must name the same public image by digest, and no patches may ship
    chk(len(images) == 1 and all("@sha256:" in i or i.startswith("vllm/") for i in images), f"stock tree: every point ran one public image {sorted(images)}")
    chk(not os.path.isdir(os.path.join(src, "patches")) or not any(os.path.isdir(os.path.join(src, "patches", x)) for x in os.listdir(os.path.join(src, "patches"))), "stock tree: no patches shipped")
junk = [os.path.join(r, x) for r, ds, fs in os.walk(shared) for x in ds + fs if x == "__pycache__" or x.endswith(".pyc") or x == ".DS_Store"]
chk(not junk, f"shared/ has no __pycache__/.pyc/.DS_Store ({len(junk)} found)")
# RB-12: nothing unfinished ships: no TODO/TBD/"Verify against" markers in point.yaml, shared docs or shared templates
markers = re.compile(r"\bTODO\b|\bTBD\b|Verify against|FIXME")
hits = [f for f in glob.glob(os.path.join(RUNS, "*", "point.yaml")) + glob.glob(os.path.join(shared, "docs", "*.md"))
        + glob.glob(os.path.join(shared, "src", IMPL, "templates", "*")) if os.path.isfile(f) and markers.search(open(f, errors="replace").read())]
chk(not hits, f"no TODO/TBD/'Verify against' markers in point.yaml, shared docs or templates ({[os.path.relpath(h, os.path.dirname(RUNS.rstrip('/'))) for h in hits][:4]})")
# RB-10: availability evidence for the accelerator libraries (official/stable channel, not a nightly) is in the reviewer notes
rn = open(os.path.join(shared, "docs", "reviewer_notes.md"), errors="replace").read() if os.path.exists(os.path.join(shared, "docs", "reviewer_notes.md")) else ""
disc_all = (open(os.path.join(shared, "docs", "software_disclosure.md"), errors="replace").read() if os.path.exists(os.path.join(shared, "docs", "software_disclosure.md")) else "") + rn
chk("## Software availability" in rn and "stable.repo.amd.com" in rn and not re.search(r"ROCm [0-9.]+ nightly(?! releases)", disc_all),
    "reviewer_notes.md has a 'Software availability' section citing AMD's stable channel; no 'ROCm x nightly' claims")
# RB-11: image provenance and dataset hash recorded
m_id = re.search(r"image ID\s*`?(sha256:[0-9a-f]{64})", rn, re.I)
chk(bool(m_id), "reviewer_notes.md records the submission image ID (sha256)")
prov_ids = {re.search(r"^image_id: (\S+)", open(p_, errors="replace").read(), re.M).group(1)
            for p_ in glob.glob(os.path.join(RUNS, "*", "server_configs", "provenance.txt")) if re.search(r"^image_id: (\S+)", open(p_, errors="replace").read(), re.M)}
if prov_ids and m_id: chk(prov_ids == {m_id.group(1)}, f"image ID in reviewer_notes.md == provenance image_id of every point {sorted(prov_ids)}")
dirty = sorted({os.path.basename(os.path.dirname(os.path.dirname(p_))) for p_ in glob.glob(os.path.join(RUNS, "*", "server_configs", "provenance.txt")) if re.search(r"^workspace: \S+-dirty", open(p_, errors="replace").read(), re.M)})
if dirty: warn(f"provenance workspace is '-dirty' at {len(dirty)} point(s): commit the scripts repo before full runs (RB-11), or explain it in reviewer_notes.md")
chk("1beb24c882122df96571cf11b390acbea388944038bc55c78b891475459014ae" in disc_all, "dataset SHA-256 1beb24c8…9014ae recorded in the disclosure")
ds = "/mnt/llm_data/krai/datasets/mlperf_agentic_inference_dataset.jsonl"
if os.path.exists(ds):
    h = hashlib.sha256()
    with open(ds, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""): h.update(chunk)
    chk(h.hexdigest() == "1beb24c882122df96571cf11b390acbea388944038bc55c78b891475459014ae", f"dataset file on disk matches the official SHA-256 ({h.hexdigest()[:12]}…)")
# RB-13: no secrets anywhere in the tree. Known secret values (read locally, never printed), token-shaped strings, and
# unredacted secret fields. events.jsonl (6-26 GB each, uploaded to PRISM) is scanned only with VERIFY_DEEP=1.
tree_root = os.path.dirname(RUNS.rstrip("/"))
known = []
for src_ in ("/home/kasun/dsv41/.swebench_token", os.path.expanduser("~/.cache/huggingface/token")):
    try: known.append(open(src_).read().strip())
    except OSError: pass
known += [os.environ[k] for k in ("SWEBENCH_SERVICE_AUTH_TOKEN", "PRISM_USER_API_TOKEN", "HF_TOKEN") if os.environ.get(k)]
known = sorted({k for k in known if len(k) >= 16})
shaped = re.compile(r"\b(?:hf_[A-Za-z0-9]{30,}|gh[pousr]_[A-Za-z0-9]{30,}|mlc_[A-Za-z0-9_-]{20,}|sk-[A-Za-z0-9]{20,})\b")
field = re.compile(r'^\s*[\w.-]*(?:token|_key|password|secret)[\w.-]*\s*:\s*["\']?([^"\'#\n]+)', re.I | re.M)
okval = re.compile(r'^(<redacted>|\$\{[A-Z_][A-Z0-9_]*(:-[^}]*)?\}|__[A-Z0-9_]+__|\{\{[A-Z0-9_]+\}\}|null|none|true|false|\d+|\*+|)$', re.I)
leaks = []
for r_, ds_, fs_ in os.walk(tree_root):
    for fn in fs_:
        f = os.path.join(r_, fn)
        if fn == "events.jsonl" and os.environ.get("VERIFY_DEEP") != "1": continue
        if fn.endswith((".whl", ".gz", ".png", ".parquet")): continue
        try:
            if fn == "events.jsonl":
                hit = any(subprocess.run(["grep", "-qF", "--", k, f]).returncode == 0 for k in known)
                if hit: leaks.append((f, "known secret value"))
                continue
            t = open(f, errors="replace").read()
        except OSError: continue
        if any(k in t for k in known): leaks.append((f, "known secret value"))
        if shaped.search(t): leaks.append((f, "token-shaped string"))
        if fn.endswith((".yaml", ".yml")):
            for m in field.finditer(t):
                key = m.group(0).split(":")[0].lower()
                if "tokens" in key or "tokenizer" in key: continue
                if not okval.match(m.group(1).strip()): leaks.append((f, f"unredacted field {key.strip()}"))
chk(not leaks, f"no secrets in the tree ({len(known)} known values checked{', events.jsonl included' if os.environ.get('VERIFY_DEEP') == '1' else ''}): "
    + ("; ".join(f"{os.path.relpath(f, tree_root)} [{why}]" for f, why in leaks[:5]) if leaks else "clean"))
# RB-14: what the documents say must be checkable inside the tree.
#  (a) every shipped patch META parses, and a patch with a PR URL is marked open or merged (not "not-opened")
for mf in sorted(glob.glob(os.path.join(shared, "src", IMPL, "patches", "*", "META.yaml"))):
    pid = os.path.basename(os.path.dirname(mf))
    try: up = (yaml.safe_load(open(mf)) or {}).get("upstream", {}) or {}
    except yaml.YAMLError as e: chk(False, f"patch {pid}: META.yaml parses ({str(e).splitlines()[0]})"); continue
    if up.get("pr"): chk(str(up.get("status", "")).split()[0] in ("open", "merged"), f"patch {pid}: upstream status '{up.get('status')}' consistent with its public PR")
#  (b) file references in RELEASE, shared docs and patch META resolve inside the tree; no local /home or /mnt/llm_data paths
docs_ = [os.path.join(tree_root, "RELEASE")] + glob.glob(os.path.join(shared, "docs", "*.md")) + glob.glob(os.path.join(shared, "src", IMPL, "patches", "*", "META.yaml"))
point_dirs = glob.glob(os.path.join(RUNS, "deepseek-v4_1-flash_C*"))
dangling, localp = [], []
for f in [x for x in docs_ if os.path.exists(x)]:
    t = open(f, errors="replace").read()
    for m in re.finditer(r"(?<![\w/.-])((?:shared/)?(?:docs|src)/[\w./-]+\.(?:md|py|sh|yaml|json|lock|diff|txt)|server_configs/[\w.-]+\.(?:log|txt|yaml|cfg|conf|md))", t):
        ref = m.group(1)
        if ref.startswith("server_configs/"): ok_ = any(os.path.exists(os.path.join(d, ref)) for d in point_dirs)
        elif ref.startswith("shared/"): ok_ = os.path.exists(os.path.join(tree_root, ref))
        else: ok_ = os.path.exists(os.path.join(shared, ref)) or os.path.exists(os.path.join(os.path.dirname(f), ref)) or os.path.exists(os.path.join(tree_root, ref))
        if not ok_: dangling.append(f"{os.path.relpath(f, tree_root)} -> {ref}")
    if re.search(r"/home/\w+/|/mnt/llm_data/", t) and not f.endswith("META.yaml"): localp.append(os.path.relpath(f, tree_root))
chk(not dangling, f"file references in RELEASE / shared docs / patch META resolve in the tree ({'; '.join(sorted(set(dangling))[:4]) or 'all resolve'})")
chk(not localp, f"no local host paths (/home, /mnt/llm_data) in RELEASE or shared docs ({localp[:3] or 'none'})")
#  (c) any text the reviewer notes say appears in report.txt really does
rep_all = "".join(open(f, errors="replace").read() for f in glob.glob(os.path.join(RUNS, "*", "report.txt")))
for m in re.finditer(r"`report\.txt`[^.\n]{0,40}?`([A-Za-z_][\w ]{2,40})`", rn):
    chk(m.group(1) in rep_all, f"reviewer_notes: '{m.group(1)}' cited as in report.txt is present in the reports")
# RB-15: metadata matches the evidence.
#  (a) dataset_type says Accuracy only where a SWE-bench result exists, so the metadata also shows exactly N = 4 (§4.3, §9.1)
acc_pts = []
for d in dirs:
    py_ = yaml.safe_load(open(os.path.join(d, "point.yaml"))) if os.path.exists(os.path.join(d, "point.yaml")) else {}
    dt = str(py_.get("dataset_type", "")); has_swe = os.path.exists(os.path.join(d, "swe_bench_results.json"))
    C_ = int(d.rsplit("_C", 1)[1]); acc_pts += [C_] if "Accuracy" in dt else []
    chk(dt == ("Accuracy + Performance" if has_swe else "Performance"), f"C{C_}: dataset_type '{dt}' matches its files (SWE-bench result {'present' if has_swe else 'absent'})")
chk(sorted(acc_pts) == sorted(SWE_POINTS), f"points declared as accuracy runs {sorted(acc_pts)} == the four SWE-bench points {sorted(SWE_POINTS)}")
#  (b) the client tokenizer and chat template are disclosed by commit and hash, and the hash matches the pinned copy
disc_txt = open(os.path.join(shared, "docs", "software_disclosure.md"), errors="replace").read() if os.path.exists(os.path.join(shared, "docs", "software_disclosure.md")) else ""
chk(bool(re.search(r"chat_template\.jinja`? from Hugging Face .*commit `?[0-9a-f]{12,40}`?.*SHA-256 `?[0-9a-f]{64}", disc_txt)), "software_disclosure.md names the client chat template's HF commit and SHA-256")
tok_dir = os.environ.get("TOK_DIR", "/mnt/llm_data/krai/models/DeepSeek-V4.1-Flash-tokenizer")
if os.path.exists(os.path.join(tok_dir, "chat_template.jinja")):
    h_ = hashlib.sha256(open(os.path.join(tok_dir, "chat_template.jinja"), "rb").read()).hexdigest()
    chk(h_ in disc_txt, f"pinned client chat_template.jinja SHA-256 {h_[:12]}... is the one named in the disclosure")
    ck = "/mnt/llm_data/krai/models/DeepSeek-V4.1-Flash"
    if os.path.isdir(ck):
        same = all(os.path.exists(os.path.join(ck, f)) and open(os.path.join(ck, f), "rb").read() == open(os.path.join(tok_dir, f), "rb").read() for f in ("tokenizer.json", "tokenizer_config.json"))
        chk(same, "client tokenizer.json / tokenizer_config.json byte-identical to the approved checkpoint")
# RB-8: the tree carries its results-record version
rel = os.path.join(os.path.dirname(RUNS.rstrip("/")), "RELEASE")
chk(os.path.exists(rel) and bool(re.match(r"^[a-z]+\d+\.\d+\b", open(rel).read())), f"RELEASE names the results-record version ({open(rel).read().split()[0] if os.path.exists(rel) else 'missing'})")
if warns: print(f"\n{warns} warning(s): not failures, but worth a look before submitting")
print("\n" + ("READY" if fails == 0 else f"NOT READY ({fails} failed checks)"))
sys.exit(0 if fails == 0 else 1)
