#!/usr/bin/env python3
"""Submission checks for the KRAI stock-image MI300X DeepSeek-V4.1-Flash points.

Usage: scripts/verify_stock.py <SUBMISSION_ROOT>/runs   Prints READY / NOT READY.

The seven points: C32 (ultra-low), C40 (low), C64 (medium), C256 (high) carry SWE-bench; C128,
C384 and C512 are submitter's choice. C_max = 512 (the highest point); regions for C_min = 32:
low 33-40, medium 41-93, high 94-512. Every point ran the same public image, recorded in
shared/src/<impl>/docker/IMAGE; only --max-num-seqs differs between points (1024 up to C256,
192 at C384 and C512), disclosed per point in server_configs/ and system_desc.json's batch.
"""
import glob
import hashlib
import json
import os
import re
import subprocess
import sys

import yaml

RUNS = sys.argv[1]
REQ = ["point.yaml", "system_desc.json", "system_power.json", "config.yaml", "report.txt", "scores.json", "sample_idx_map.json",
       "performance/result_summary.json", "metrics/final_snapshot.json", "accuracy/accuracy_results.json",
       "server_configs/server_config_resolved.yaml", "server_configs/server_cmd.txt", "server_configs/bench_config_resolved.yaml",
       "server_configs/net_baseline_s.txt", "server_configs/provenance.txt", "server_configs/README.md",
       "server_configs/nginx_dp_router.conf", "server_configs/nginx_dp_router.log"]
REGION = {32: "low_latency", 40: "low_concurrency", 64: "med_concurrency", 256: "high_concurrency"}
SWE_POINTS = {32, 40, 64, 256}
SEEDS = (10487924139932647040, 586478644936801402, 9315206023656308754)
fails = 0
warns = 0


def warn(msg):
    global warns
    print("WARN " + msg)
    warns += 1


def chk(ok, msg):
    global fails
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        fails += 1


dirs = sorted(glob.glob(os.path.join(RUNS, "deepseek-v4_1-flash_C*")), key=lambda d: int(d.rsplit("_C", 1)[1]))
cs = {int(d.rsplit("_C", 1)[1]) for d in dirs}
chk(len(dirs) >= 7, f"{len(dirs)} points found (>= 7 required: 1 + 3 + 3 regions)")
CMAX = 512  # declared max_supported_concurrency; must be the highest submitted point
chk(SWE_POINTS <= cs, f"mandatory region points present {sorted(SWE_POINTS)}")
chk(bool(cs) and max(cs) == CMAX, f"highest point {max(cs) if cs else None} == {CMAX} (declared max_supported_concurrency)")
PER_POINT_FIELDS = {"tps_utilization", "tensor_parallel", "pipeline_parallel", "expert_parallel", "data_parallel",
                    "disaggregated", "batch", "config_summary", "config_summary_notes"}
sysh = set()
cohorts = set()
swe = []
images = set()
shared = os.path.join(os.path.dirname(RUNS.rstrip("/")), "shared")
impl = next(iter(glob.glob(os.path.join(shared, "src", "*"))), "")
image_file = os.path.join(impl, "docker", "IMAGE")
declared_image = open(image_file).read().strip() if os.path.exists(image_file) else None

for d in dirs:
    C = int(d.rsplit("_C", 1)[1])
    tag = f"C{C}"
    for f in REQ:
        chk(os.path.exists(os.path.join(d, f)), f"{tag}: {f} present")
    logs = sorted(f for f in glob.glob(os.path.join(d, "server_configs", "model_server*.log")) if not f.endswith(".startup.log"))
    chk(bool(logs), f"{tag}: server log present")
    starts = sorted(glob.glob(os.path.join(d, "server_configs", "model_server*.startup.log")))
    chk(len(starts) == len(logs), f"{tag}: one startup log per replica log ({len(starts)})")
    cap_args = re.search(r"--max-num-seqs (\d+)", open(os.path.join(d, "server_configs", "provenance.txt")).read()) if os.path.exists(os.path.join(d, "server_configs", "provenance.txt")) else None
    for sl in starts:
        t = open(sl, errors="replace").read()
        chk("non-default args" in t and "GPU KV cache size" in t and bool(cap_args) and f"'max_num_seqs': {cap_args.group(1)}" in t,
            f"{tag}: {os.path.basename(sl)} shows vLLM's non-default args with max_num_seqs {cap_args.group(1) if cap_args else '?'} and the KV pool")
    sd = json.load(open(os.path.join(d, "system_desc.json"))) if os.path.exists(os.path.join(d, "system_desc.json")) else {}
    if sd:
        sharedpart = {k: v for k, v in sd.items() if k not in PER_POINT_FIELDS}
        sysh.add(("system_desc.json", hashlib.sha256(json.dumps(sharedpart, sort_keys=True).encode()).hexdigest()))
        par = {k: sd.get(k) for k in ("tensor_parallel", "pipeline_parallel", "expert_parallel", "data_parallel")}
        ok = all(isinstance(v, int) and v >= 1 for v in par.values())
        chk(ok, f"{tag}: parallelism declared {par}")
        if ok:
            a_rep = par["tensor_parallel"] * par["pipeline_parallel"] * par["expert_parallel"]
            chk(par["data_parallel"] == 8 // a_rep, f"{tag}: maximal engagement DP {par['data_parallel']} == floor(8 / A_replica {a_rep})")
        chk(sd.get("max_supported_concurrency") == CMAX, f"{tag}: system_desc max_supported_concurrency {sd.get('max_supported_concurrency')} == {CMAX}")
    if os.path.exists(os.path.join(d, "system_power.json")):
        sysh.add(("system_power.json", hashlib.sha256(open(os.path.join(d, "system_power.json"), "rb").read()).hexdigest()))
    # the resolved config must equal the running container's arguments recorded in provenance.txt
    pv = open(os.path.join(d, "server_configs", "provenance.txt")).read() if os.path.exists(os.path.join(d, "server_configs", "provenance.txt")) else ""
    m = re.search(r"^server args: (.*)$", pv, re.M)
    rec = m.group(1) if m else ""
    rcp = os.path.join(d, "server_configs", "server_config_resolved.yaml")
    reps = []
    if os.path.exists(rcp) and rec:
        reps = (yaml.safe_load(open(rcp).read()) or {}).get("replicas", [])
        chk(len(reps) == len(logs), f"{tag}: {len(reps)} replicas in the resolved config, {len(logs)} replica logs")
        for i, rep in enumerate(reps):
            va = {k: str(v).strip("'") for k, v in (rep.get("vllm_args") or {}).items()}
            want = {k: (re.search(rf"--{k} (\S+)", rec).group(1) if re.search(rf"--{k} (\S+)", rec) else None)
                    for k in ("tensor-parallel-size", "gpu-memory-utilization", "max-num-seqs", "max-model-len", "max-num-batched-tokens")}
            bad = {k: (want[k], va.get(k)) for k in want if want[k] is not None and want[k] != va.get(k)}
            same_graph = ("FULL_DECODE_ONLY" in rec) == ("FULL_DECODE_ONLY" in va.get("compilation-config", ""))
            same_replay = ("--no-swa-bounded-replay" in rec) == ("no-swa-bounded-replay" in va)
            chk(not bad and same_graph and same_replay, f"{tag}: replica {i} resolved vLLM args match provenance 'server args' {bad or ''}".rstrip())
            chk(declared_image is not None and rep.get("image") == declared_image, f"{tag}: replica {i} image is the declared public image")
    mi = re.search(r"^image: (\S+)", pv, re.M)
    if mi:
        images.add(mi.group(1))
    if sd and reps:
        va0 = {k: str(v).strip("'") for k, v in (reps[0].get("vllm_args") or {}).items()}
        chk(sd.get("tensor_parallel") == int(va0.get("tensor-parallel-size", 1)) and sd.get("data_parallel") == len(reps)
            and sd.get("batch") == int(va0.get("max-num-seqs", 0)),
            f"{tag}: system_desc TP{sd.get('tensor_parallel')} DP{sd.get('data_parallel')} batch {sd.get('batch')} == launch record")
    rp = os.path.join(d, "report.txt")
    if os.path.exists(rp):
        m = re.search(r"^Total samples failed: (\d+)", open(rp).read(), re.M)
        chk(m is not None and m.group(1) == "0", f"{tag}: Total samples failed {m.group(1) if m else '?'} == 0")
    rl = os.path.join(d, "server_configs", "nginx_dp_router.log")
    if os.path.exists(rl):
        st, other = {}, {}
        for line in open(rl, errors="replace"):
            t = line.split()
            if len(t) >= 4 and t[0].replace(".", "").isdigit():
                bucket = st if t[1] != "-" else other
                bucket[t[3]] = bucket.get(t[3], 0) + 1
        chk(bool(st) and set(st) <= {"200", "499"}, f"{tag}: benchmark (session) requests all 200 {st} (499 = client closed)")
        bad = {k: v for k, v in other.items() if k not in ("200", "499")}
        if bad:
            notes = open(os.path.join(shared, "docs", "reviewer_notes.md"), errors="replace").read() if os.path.exists(os.path.join(shared, "docs", "reviewer_notes.md")) else ""
            chk("non-benchmark" in notes, f"{tag}: sessionless non-200 requests {bad} disclosed in reviewer_notes.md ('non-benchmark')")
    p = yaml.safe_load(open(os.path.join(d, "point.yaml"))) if os.path.exists(os.path.join(d, "point.yaml")) else {}
    ai = p.get("runtime_settings", {}).get("agentic_inference", {})
    rt = p.get("runtime_settings", {}).get("runtime", {})
    chk(ai.get("enable_salt") is True and ai.get("inject_tool_delay") is True and ai.get("stop_issuing_on_first_user_complete") is False, f"{tag}: point.yaml agentic flags")
    chk(isinstance(ai.get("num_trajectories_to_issue"), int) and ai["num_trajectories_to_issue"] > 0 and ai["num_trajectories_to_issue"] % 613 == 0,
        f"{tag}: trajectories {ai.get('num_trajectories_to_issue')} multiple of 613")
    chk(p.get("concurrency") == C and p.get("region") == REGION.get(C, "submitters_choice"), f"{tag}: concurrency/region {p.get('region')}")
    chk(p.get("runtime_settings", {}).get("min_duration_ms") == (600000 if C <= 32 else 2400000), f"{tag}: min_duration_ms")
    chk((rt.get("scheduler_rng_seed"), rt.get("sample_index_rng_seed"), rt.get("model_seed")) == SEEDS and p.get("seed_set") == "A", f"{tag}: seed set A")
    chk(p.get("model_name") == "deepseek-v4_1-flash" and p.get("model_precision") == "MXFP4" and p.get("division") == "Standardized"
        and p.get("max_supported_concurrency") == CMAX, f"{tag}: model/division fields")
    chk(p.get("checkpoint", {}).get("revision") == "dba1be0a40aa45a94ad051997016db3960a90277", f"{tag}: checkpoint revision")
    sdc = p.get("speculative_decoding", {}).get("configuration", {})
    chk(p.get("speculative_decoding", {}).get("algorithm") == "dspark" and sdc.get("num_speculative_tokens") == 5 and sdc.get("enable_adaptive_verification") is False, f"{tag}: DSpark block")
    chk(bool(re.match(r"^\d{4}-\d{2}-C[01]$", str(p.get("target_cohort", "")))), f"{tag}: target_cohort {p.get('target_cohort')}")
    cohorts.add(str(p.get("target_cohort")))
    w = p.get("warmup", {})
    chk(all(k in w for k in ("logs_retained", "link_logs", "initialization_steps")) and "{{" not in json.dumps(p), f"{tag}: warmup block + no unfilled placeholders")
    chk(all(".." not in str(p.get(k, "")) for k in ("shared_src", "shared_docs")) and p.get("shared_src") and p.get("shared_docs"), f"{tag}: shared_src/shared_docs")
    cfgp = os.path.join(d, "config.yaml")
    if os.path.exists(cfgp):
        cfg = yaml.safe_load(open(cfgp))
        mp = cfg.get("model_params", {})
        ck = mp.get("chat_template_kwargs", {})
        chk(mp.get("temperature") == 1.0 and mp.get("top_k") == 0 and mp.get("top_p") == 0.95 and mp.get("max_new_tokens") == 8192
            and str(mp.get("streaming")) == "on" and ck.get("thinking") is True and ck.get("reasoning_effort") == "max", f"{tag}: sampling params")
        chk(cfg.get("submission_ref", {}).get("ruleset") == "mlperf-endpoints-v1.0-2026-10-C1-A", f"{tag}: ruleset")
    rs = os.path.join(d, "performance", "result_summary.json")
    if os.path.exists(rs):
        r = json.load(open(rs))
        dur = (r.get("duration_ns") or 0) / 1e9
        chk(dur >= (600 if C <= 32 else 2400), f"{tag}: perf duration {dur:.0f} s >= minimum")
        o = (r.get("output_sequence_lengths_full_run") or {})
        osl = ((o.get("output_sequence_lengths") or {}).get("avg"))
        valid = osl is not None and not o.get("partial") and (o.get("n_turns_counted") or 1) > 0
        chk(valid and 793 <= osl <= 970, f"{tag}: OSL per-turn mean {osl} in 793..970 (valid={valid})")
    sc = os.path.join(d, "scores.json")
    if os.path.exists(sc):
        s = json.load(open(sc)).get("score")
        chk(s is not None and s >= 0.5236, f"{tag}: inline accuracy {s} >= 0.5236")
    if C in SWE_POINTS:
        sw = os.path.join(d, "swe_bench_results.json")
        chk(os.path.exists(sw), f"{tag}: swe_bench_results.json present (mandatory point)")
        m = re.search(r"swe_bench: ([0-9.]+)", open(rp).read()) if os.path.exists(rp) else None
        if m:
            swe.append(float(m.group(1)))
    else:
        chk(not os.path.exists(os.path.join(d, "swe_bench_results.json")), f"{tag}: no SWE-bench at a non-region point")

chk(len({h for f, h in sysh if f == "system_desc.json"}) <= 1 and len({h for f, h in sysh if f == "system_power.json"}) <= 1,
    "system_desc.json shared fields and system_power.json identical across points")
chk(len(cohorts) == 1, f"target_cohort identical across points ({cohorts})")
if swe:
    chk(len(swe) == 4 and sum(swe) / len(swe) >= 0.964, f"SWE-bench mean over region points {sum(swe)/len(swe):.4f} >= 0.964 ({len(swe)} points)")
chk(declared_image is not None and images == {declared_image}, f"every point ran the declared public image (provenance: {sorted(images)})")
for f in ("README.md", "docker/IMAGE", "scripts/serve.sh", "scripts/run_point.sh", "scripts/start_router.sh", "nginx_dp2_router.conf", "bench_template.yaml"):
    chk(os.path.exists(os.path.join(impl, f)), f"shared/src/{os.path.basename(impl)}/{f} present")
for f in ("software_disclosure.md", "reviewer_notes.md", "network_topology.md"):
    pth = os.path.join(shared, "docs", f)
    chk(os.path.exists(pth), f"shared/docs/{f} present")
    if os.path.exists(pth):
        chk("@@" not in open(pth).read() and "{{" not in open(pth).read(), f"shared/docs/{f} has no unfilled placeholder")

# dataset_type says Accuracy only where a SWE-bench result exists, so the metadata shows exactly N = 4 (§4.3, §9.1)
acc_pts = []
for d in dirs:
    C = int(d.rsplit("_C", 1)[1])
    py = yaml.safe_load(open(os.path.join(d, "point.yaml"))) if os.path.exists(os.path.join(d, "point.yaml")) else {}
    dt = str(py.get("dataset_type", "")); has_swe = os.path.exists(os.path.join(d, "swe_bench_results.json"))
    acc_pts += [C] if "Accuracy" in dt else []
    chk(dt == ("Accuracy + Performance" if has_swe else "Performance"), f"C{C}: dataset_type '{dt}' matches its files (SWE-bench result {'present' if has_swe else 'absent'})")
chk(sorted(acc_pts) == sorted(SWE_POINTS), f"points declared as accuracy runs {sorted(acc_pts)} == the four SWE-bench points {sorted(SWE_POINTS)}")

# no secrets anywhere in the tree: known secret values (read locally, never printed), token-shaped strings, unredacted
# secret fields. events.jsonl (GBs, uploaded to PRISM) is scanned for the known values only with VERIFY_DEEP=1.
tree_root = os.path.dirname(RUNS.rstrip("/"))
known = []
for src in ("/home/kasun/dsv41/.swebench_token", os.path.expanduser("~/.cache/huggingface/token")):
    try: known.append(open(src).read().strip())
    except OSError: pass
known += [os.environ[k] for k in ("SWEBENCH_SERVICE_AUTH_TOKEN", "PRISM_USER_API_TOKEN", "HF_TOKEN") if os.environ.get(k)]
known = sorted({k for k in known if len(k) >= 16})
shaped = re.compile(r"\b(?:hf_[A-Za-z0-9]{30,}|gh[pousr]_[A-Za-z0-9]{30,}|mlc_[A-Za-z0-9_-]{20,}|sk-[A-Za-z0-9]{20,})\b")
field = re.compile(r'^\s*[\w.-]*(?:token|_key|password|secret)[\w.-]*\s*:\s*["\']?([^"\'#\n]+)', re.I | re.M)
okval = re.compile(r'^(<redacted>|__[A-Z_]+__|\$\{[A-Z_][A-Z0-9_]*(:-[^}]*)?\}|null|none|true|false|\d+|\*+|)$', re.I)
leaks = []
for r_, _, fs_ in os.walk(tree_root):
    for fn in fs_:
        f = os.path.join(r_, fn)
        if fn == "events.jsonl":
            if os.environ.get("VERIFY_DEEP") == "1" and any(subprocess.run(["grep", "-qF", "--", k, f]).returncode == 0 for k in known):
                leaks.append((f, "known secret value"))
            continue
        try: t = open(f, errors="replace").read()
        except OSError: continue
        if any(k in t for k in known): leaks.append((f, "known secret value"))
        if shaped.search(t): leaks.append((f, "token-shaped string"))
        if fn.endswith((".yaml", ".yml")):
            for m in field.finditer(t):
                key = m.group(0).split(":")[0].lower()
                if "tokens" in key or "tokenizer" in key: continue
                if not okval.match(m.group(1).strip()): leaks.append((f, f"unredacted field {key.strip()}"))
chk(bool(known), f"secret scan has known values to look for ({len(known)})")
chk(not leaks, "no secrets in the tree" + (" (events.jsonl included)" if os.environ.get("VERIFY_DEEP") == "1" else "") + ": "
    + ("; ".join(f"{os.path.relpath(f, tree_root)} [{why}]" for f, why in leaks[:5]) if leaks else "clean"))

# what the documents cite must resolve inside the tree, and no local host paths leak into them
docs = [os.path.join(tree_root, "RELEASE")] + glob.glob(os.path.join(shared, "docs", "*.md"))
dangling, localp = [], []
for f in [x for x in docs if os.path.exists(x)]:
    t = open(f, errors="replace").read()
    for m in re.finditer(r"(?<![\w/.-])((?:shared/)?(?:docs|src)/[\w./-]+\.(?:md|py|sh|yaml|json|txt|conf)|server_configs/[\w.-]+\.(?:log|txt|yaml|conf|md))", t):
        ref = m.group(1)
        if ref.startswith("server_configs/"): ok = any(os.path.exists(os.path.join(d, ref)) for d in dirs)
        elif ref.startswith("shared/"): ok = os.path.exists(os.path.join(tree_root, ref))
        else: ok = os.path.exists(os.path.join(shared, ref))
        if not ok: dangling.append(f"{os.path.relpath(f, tree_root)} -> {ref}")
    if re.search(r"/home/\w+/|/mnt/llm_data/", t): localp.append(os.path.relpath(f, tree_root))
chk(not dangling, f"file references in RELEASE / shared docs resolve in the tree ({'; '.join(sorted(set(dangling))[:4]) or 'all resolve'})")
chk(not localp, f"no local host paths in RELEASE or the shared docs ({localp[:3] or 'none'})")

# the client chat template is disclosed by HF commit and SHA-256, and that hash is the pinned copy the client used
disc = open(os.path.join(shared, "docs", "software_disclosure.md"), errors="replace").read() if os.path.exists(os.path.join(shared, "docs", "software_disclosure.md")) else ""
chk(bool(re.search(r"chat_template\.jinja`? from Hugging Face .*commit `?[0-9a-f]{12,40}`?.*SHA-256 `?[0-9a-f]{64}", disc)), "software_disclosure.md names the client chat template's HF commit and SHA-256")
tpl = "/home/kasun/dsv41/tokenizers/deepseek-v4.1-flash/chat_template.jinja"
if os.path.exists(tpl):
    h = hashlib.sha256(open(tpl, "rb").read()).hexdigest()
    chk(h in disc, f"pinned client chat_template.jinja SHA-256 {h[:12]}... is the one named in the disclosure")
chk(os.path.exists(os.path.join(tree_root, "RELEASE")), "RELEASE present")

print(f"\n{'READY' if fails == 0 else 'NOT READY'}: {fails} failed, {warns} warnings")
sys.exit(0 if fails == 0 else 1)
