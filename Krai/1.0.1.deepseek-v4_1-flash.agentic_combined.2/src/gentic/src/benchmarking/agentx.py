"""AgentX (SemiAnalysis InferenceX, https://inferencex.semianalysis.com/agentx): an agentic coding benchmark that replays
393 recorded Claude Code sessions (main-agent turns, parallel subagents, tool time; median input 142k tokens, median
output 444) closed loop at a fixed number of concurrent agent clients. Its client is AIPerf in the agentx-harness
package (`agentx profile`); the traces are public Hugging Face datasets.

A bench config with an `agentx:` section makes an MLPerf-harness run an AgentX run: the server is launched as for MLPerf
(param_search_multireplica_mlperf.sh), and the client is the `agentx profile` command prepare_runs writes to
client_cmd.txt. The client runs on the host from a virtual environment on the data storage (made on the login node:
compute nodes need no network), with the traces (a prepared `datasets` cache, read offline) and the served model's
tokenizer (a local folder: offline, AIPerf takes a repo id only when the whole snapshot is cached) in a Hugging Face home
of its own (the shared cache's hub/ is the serving containers', root's). Its results:
common.experiment.agentx_results (Run.results()).

    agentx:
      harness: agentx-harness==1.0.12                   # the client package (InferenceX's pin)
      dataset: semianalysis_cc_traces_weka_062126        # its loader (--public-dataset)
      hf_dataset: semianalysisai/cc-traces-weka-062126   # the loader's corpus, downloaded before the run
      duration_s: 3600                                   # the measured window (AgentX: 3600; at least 900)
      warmup_requests_per_lane: 10                       # optional: the cache-pressure warmup (AgentX: 10)
      warmup_grace_period_s: 1800                        # optional: how long the warmup's replies may take
      max_context_length: 262144                         # optional: drop traces longer than the server's context
      random_seed: 42                                    # optional (AgentX: 42)

A profiled run's window (launch.profile_window) counts from the start of the measured phase (MEASURED, in the client's
log), not from the client's start: the warmup before it takes minutes, and longer with more warmup requests. Writing the
trace stalls the server for minutes, which AgentX's coverage check (latency signal over 95% of a window of at least
900 s) fails, so a traced run measures only until shortly after its window (TRACE_TAIL_S), below that minimum: its
numbers are not compared (auto mode judges unprofiled runs), its trace is.
"""
from __future__ import annotations

import os
import shutil
import subprocess

from common.layout import slug
from common.platforms import data_dir, tools_dir

# Shorter runs than the AgentX scenario's minimum need --unsafe-override, which marks the result submission_valid=false
MIN_DURATION_S = 900
TRACE_TAIL_S = 60  # a traced run's measured phase goes on this long after its trace window
REQUIRED = ("harness", "dataset", "hf_dataset")
# The client's log line that starts the measured phase
MEASURED = "Phase profiling (profiling) started"
TOKENIZER_FILES = ("tokenizer*", "special_tokens_map.json", "config.json")
# AgentX's prompts are synthetic, so its rules fix speculative decoding's acceptance at the golden length, measured per
# model, draft method and draft count with thinking on, on SPEED-Bench coding (InferenceX
# infx/golden_al_distribution/dsv41flash_dspark.yaml); vLLM accepts it with rejection_sample_method synthetic
GOLDEN_ACCEPTANCE = {("deepseek-ai/DeepSeek-V4.1-Flash", "dspark"): {3: 2.90, 4: 3.26, 5: 3.51}}


def is_agentx(bench_config):
    return bool((bench_config or {}).get("agentx"))


def duration(cfg):
    """The measured window in seconds."""
    return int(cfg.get("duration_s", 3600))


def acceptance_problem(model, spec):
    """Why a vLLM speculative-config breaks AgentX's acceptance rule (GOLDEN_ACCEPTANCE), or None: drafts are accepted
    synthetically, at the golden length of their draft count (a C32 trial kept 5 drafts' 3.51 at 3 drafts)."""
    if not isinstance(spec, dict) or not spec.get("method"):
        return None
    if spec.get("rejection_sample_method") != "synthetic":
        return (f"AgentX's prompts are synthetic: its rules accept the golden length (rejection_sample_method "
                f"synthetic), not {spec.get('rejection_sample_method')!r}")
    golden = GOLDEN_ACCEPTANCE.get((model, spec.get("method")), {})
    k, length = spec.get("num_speculative_tokens"), spec.get("synthetic_acceptance_length")
    if k not in golden:
        return f"AgentX has no golden acceptance length for {spec.get('method')} with {k} drafts on {model}"
    if length != golden[k]:
        return (f"AgentX's rules fix the acceptance length at {k} drafts to its golden {golden[k]}, not {length} "
                f"(golden: {', '.join(f'{n} drafts {a}' for n, a in sorted(golden.items()))})")
    return None


def problem(cfg):
    """Why a bench config's agentx section cannot run, or None."""
    missing = [k for k in REQUIRED if not cfg.get(k)]
    if missing:
        return f"agentx: needs {', '.join(missing)} (benchmarking/agentx.py lists the fields)"
    try:
        if duration(cfg) > 0:
            return None
    except (TypeError, ValueError):
        pass
    return f"agentx.duration_s {cfg.get('duration_s')!r}: a positive number of seconds"


def client_dir(harness):
    """The client's virtual environment on the data storage, one per harness version."""
    return os.path.join(tools_dir(), slug(harness))


def hf_home():
    """The client's Hugging Face home (the trace datasets)."""
    return os.path.join(data_dir(), "gentic", "agentx", "hf")


def ensure_client(harness, log=print):
    """The client's environment (made with uv when missing); returns its folder."""
    venv = client_dir(harness)
    if os.path.isfile(os.path.join(venv, "bin", "agentx")):
        return venv
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError(f"the AgentX client ({harness}) is not installed in {venv}, and uv is not on PATH to make it")
    log(f"Installing the AgentX client {harness} in {venv}")
    subprocess.run([uv, "venv", "-q", "--allow-existing", "-p", "3.12", venv], check=True)
    subprocess.run([uv, "pip", "install", "-q", "-p", os.path.join(venv, "bin", "python"), harness], check=True)
    return venv


def client_env():
    """The client's environment variables: its Hugging Face home, the traces read offline (prepared beforehand)."""
    return {"HF_HOME": hf_home(), "HF_DATASETS_OFFLINE": "1"}


def ensure_inputs(venv, hf_dataset, model, revision=None, log=print):
    """Prepare the trace corpus and download the model's tokenizer (at `revision`) into the client's Hugging Face home
    (on the login node; what is there already is kept). Returns the tokenizer's folder."""
    log(f"AgentX traces {hf_dataset} and the {model} tokenizer in {hf_home()}")
    env = dict(os.environ, HF_HOME=hf_home())
    subprocess.run([os.path.join(venv, "bin", "python"), "-c", "import sys, datasets; "
                    "datasets.load_dataset(sys.argv[1], split='train')", hf_dataset], check=True, env=env,
                   stdout=subprocess.DEVNULL)
    out = subprocess.run([os.path.join(venv, "bin", "hf"), "download", "--quiet", model,
                          *(["--revision", revision] if revision else []),
                          *(a for pattern in TOKENIZER_FILES for a in ("--include", pattern))],
                         check=True, env=env, capture_output=True, text=True).stdout
    return out.strip().splitlines()[-1]


def traced_cap(cfg):
    """The latest second a traced run's measured phase lasts (the bench's duration, below AgentX's minimum: module
    docstring); a trace window must end before it to be recorded (prepare_runs.profile_window checks it)."""
    return min(duration(cfg), MIN_DURATION_S - 1)


def measured_s(cfg, trace_window=None):
    """How long a run's measured phase lasts: the bench's duration; a traced run's (trace_window {start_s,
    duration_s}) ends TRACE_TAIL_S after its window, at most at traced_cap."""
    if not trace_window:
        return duration(cfg)
    return min(traced_cap(cfg), trace_window["start_s"] + trace_window["duration_s"] + TRACE_TAIL_S)


def command(cfg, venv, urls, model, tokenizer, concurrency, out_dir, trace_window=None):
    """The `agentx profile` argv of one run: `cfg` is the bench config's agentx section, `urls` the servers, `model`
    the served model, `tokenizer` its tokenizer's folder, `out_dir` the artifact folder; trace_window {start_s,
    duration_s}: a traced run's, which ends its measured phase early (measured_s)."""
    seconds = measured_s(cfg, trace_window)
    argv = [os.path.join(venv, "bin", "agentx"), "profile"]
    for url in urls:
        argv += ["--url", url, "--server-metrics", f"{url}/metrics"]
    argv += ["--model", model, "--tokenizer", tokenizer, "--tokenizer-trust-remote-code",
             "--concurrency", str(concurrency), "--benchmark-duration", str(seconds)]
    for key, flag in (("warmup_requests_per_lane", "--warmup-requests-per-lane"),
                      ("warmup_grace_period_s", "--warmup-grace-period"),
                      ("max_context_length", "--max-context-length"),
                      ("random_seed", "--random-seed")):
        if cfg.get(key) is not None:
            argv += [flag, str(cfg[key])]
    if seconds < MIN_DURATION_S:
        argv.append("--unsafe-override")
    return argv + ["--public-dataset", cfg["dataset"], "--output-artifact-dir", out_dir]

