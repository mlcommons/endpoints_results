"""One experiment folder: the runs a benchmark made, and the files every later stage reads and writes.

    exp = Experiment.open(path)  # a folder; Experiment.open() is the latest (layout.resolve(args): by flags)
    exp.runs                     the runs (vLLM args, model, where results and traces are)
    exp.run("base")              one run; exp.run() is the first profiled one
    exp.mode                     "latency" or "throughput", from the load the benchmark ran
    exp.stage_dir("kernels")     <experiment>/kernels/

Two layouts are read:

- experiment.json (`benchmarking quick`, `benchmarking mlperf`): the contract every library reads, see
  `write_experiment`;
- manifest.txt alone (MLPerf experiments made before experiment.json): one line per run with the arguments of
  scripts/param_search_multireplica_mlperf.sh, plus configs/server_config.yaml and bench_config.yaml.
"""
from __future__ import annotations

import argparse
import functools
import glob
import json
import os
import re
import shlex
import socket
import subprocess
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

from . import layout
from .errors import InputError

SCHEMA_VERSION = 1
# Positions in the argument list prepare_runs.py passes to scripts/param_search_multireplica_mlperf.sh
ARG = {"bench_size": 0, "scenario": 1, "platform": 2, "bench_mode": 3, "patch": 4, "signature": 5, "model": 6,
       "num_replicas": 7, "gpus_per_server": 8, "profile": 9, "vllm_image": 11, "client_image": 12, "data_folder": 13,
       "kernel_results_dir": 14, "bench_results": 15, "profiles_dir": 16, "env_count": 19}

# The patch argument of an unpatched run (prepare_runs: no_patch; older manifests the others)
NO_PATCH = ("", "none", "false", "no_patch")

# Up to this many concurrent requests the benchmark measures single-stream / low-latency serving
LATENCY_MAX_CONCURRENCY = 4


@dataclass
class Run:
    run_id: str
    model: str
    vllm_args: List[str] = field(default_factory=list)
    envs: List[str] = field(default_factory=list)  # "KEY=VALUE"
    profile: bool = False
    bench_results: str = ""  # folder with the benchmark's results (bench.json or report.txt, timeline.txt)
    profiles_dir: str = ""  # folder with replica-<i>/trace.nsys-rep
    vllm_image: str = ""
    data_folder: str = ""  # holds hf_cache/ (default: the platform's data folder)
    patch: Optional[str] = None  # overlay folder the run served with (None: the stock image)
    gpus: Optional[str] = None
    bench: Dict = field(default_factory=dict)  # load: concurrency, num_prompts, input_len, output_len
    engine: str = "vllm"  # common.engines: vllm_args are this engine's server flags
    server_gpus: int = 0  # GPUs per server (MLPerf-harness runs; 0: not recorded, gpus_per_server reads the flags)

    def flags(self) -> Dict:
        """The server's flags (vllm_args, in its engine's names): {name: value}, from `--name value`, `--name=value`
        or a bare `--name` (True), each value as YAML reads it (layout.parse_value: 128 an int, a JSON flag a dict)."""
        out, args = {}, self.vllm_args
        for i, a in enumerate(args):
            if not a.startswith("--"):
                continue
            name, eq, value = a[2:].partition("=")
            if not eq:
                nxt = args[i + 1] if i + 1 < len(args) else None
                value = True if nxt is None or nxt.startswith("--") else nxt
            out[name] = layout.parse_value(value) if isinstance(value, str) else value
        return out

    def gpus_per_server(self) -> int:
        """The GPUs of one server: as recorded (server_gpus), else from the run's flags (Engine.gpus), so a run made
        before it was recorded still compares per GPU."""
        from .engines import ENGINES
        return self.server_gpus or ENGINES[self.engine].gpus(self.flags())

    def flag(self, name, default=None):
        """One server flag's value (flags()), or default."""
        return self.flags().get(name, default)

    def model_config_path(self):
        """config.json of the served model in the Hugging Face cache (the run's --revision, else the newest
        snapshot), or None."""
        if os.path.isfile(os.path.join(self.model, "config.json")):
            return os.path.join(self.model, "config.json")
        repo = "models--" + self.model.replace("/", "--")
        from .platforms import data_dir
        snapshots = os.path.join(self.data_folder or data_dir(), "hf_cache", "hub", repo, "snapshots")
        revision = self.flag("revision")  # the snapshot the run served, when it names one
        if isinstance(revision, str) and os.path.isfile(os.path.join(snapshots, revision, "config.json")):
            return os.path.join(snapshots, revision, "config.json")
        hits = sorted(glob.glob(os.path.join(snapshots, "*", "config.json")), key=os.path.getmtime)
        return hits[-1] if hits else None

    def results(self) -> Dict:
        """Headline benchmark metrics: bench.json of `vllm bench serve` (quick runs), the MLPerf client's
        performance/result_summary.json and report.txt (same keys, plus inline accuracy and mean OSL), the AgentX
        client's export (agentx_results), else {}."""
        path = os.path.join(self.bench_results, "bench.json")
        if not os.path.isfile(path):
            return mlperf_results(self.bench_results) or agentx_results(self.bench_results, self.gpus_per_server())
        d = read_json(path)
        keys = ("completed", "duration", "request_throughput", "output_throughput", "total_token_throughput",
                "mean_ttft_ms", "median_ttft_ms", "p99_ttft_ms", "mean_tpot_ms", "median_tpot_ms", "p99_tpot_ms",
                "mean_itl_ms", "median_e2el_ms")
        return {k: d[k] for k in keys if k in d}


def mlperf_results(folder) -> Dict:
    """An MLPerf Endpoints run's headline metrics, in the quick benchmark's names (latencies in ms)."""
    path = os.path.join(folder or "", "performance", "result_summary.json")
    if not os.path.isfile(path):
        return {}
    d = read_json(path)
    ms = lambda key, stat: d[key][stat] / 1e6 if isinstance(d.get(key), dict) and d[key].get(stat) is not None \
        else None  # noqa: E731
    out = {"completed": d.get("n_samples_completed"), "duration": (d.get("duration_ns") or 0) / 1e9,
           "request_throughput": d.get("qps"), "output_throughput": d.get("tps"),
           "mean_ttft_ms": ms("ttft", "avg"), "median_ttft_ms": ms("ttft", "median"),
           "mean_tpot_ms": ms("tpot", "avg"), "median_tpot_ms": ms("tpot", "median"),
           "median_e2el_ms": ms("latency", "median"), "interactivity": d.get("e2e_avg_interactivity"),
           "p99_e2el_ms": (((d.get("latency") or {}).get("percentiles") or {}).get("99.0") or 0) / 1e6 or None,
           # the Endpoints rules' metrics: system_tps (tps) against e2e_avg_interactivity, plus TTFT P90
           "p90_ttft_ms": (((d.get("ttft") or {}).get("percentiles") or {}).get("90.0") or 0) / 1e6 or None}
    report = os.path.join(folder, "report.txt")
    if os.path.isfile(report):
        with open(report, encoding="utf-8", errors="replace") as f:
            text = f.read()
        m = re.search(r"^\s+performance: ([0-9.]+)", text, re.M)  # the inline accuracy of the agentic dataset
        if m:
            out["inline_accuracy"] = float(m.group(1))
        m = re.search(r"OSL per-turn mean[^:]*: ([0-9.]+) tokens", text)
        if m:
            out["osl_mean"] = float(m.group(1))
    return {k: v for k, v in out.items() if v is not None}


def _aiperf(d, key, stat="avg", unit=None):
    """A statistic of an AIPerf export's metric, converted to `unit` (ms or s) from the unit the export states."""
    m = d.get(key)
    if not isinstance(m, dict) or m.get(stat) is None:
        return None
    scale = {"ns": 1e-9, "us": 1e-6, "ms": 1e-3, "s": 1.0, "sec": 1.0}
    return float(m[stat]) * (scale[m["unit"]] / scale[unit] if unit and m.get("unit") in scale else 1)


def judged_by(*results):
    """(key, unit) of the throughput these results (Run.results()) are judged and shown by: output tok/s per GPU when
    every one has it (AgentX: a TP4 server against a TP8 one), else output tok/s."""
    if results and all("output_throughput_per_gpu" in r for r in results):
        return "output_throughput_per_gpu", "output tok/s per GPU"
    return "output_throughput", "output tok/s"


def compared(*results):
    """The throughput of each of these results, all by the same key (judged_by)."""
    key, _ = judged_by(*results)
    return [r.get(key) or 0 for r in results]


def agentx_results(folder, gpus=0) -> Dict:
    """An AgentX run's headline metrics (benchmarking/agentx.py), in the quick benchmark's names (latencies in ms):
    throughput, TTFT and interactivity (AIPerf's output tokens per second per user), plus the mean input and output
    lengths, and with the server's GPUs the output throughput per GPU (what AgentX compares across servers). From the
    client's aggregate export (GenAI-Perf format: one entry per metric, {unit, avg, p50, p90, ...})."""
    paths = sorted(glob.glob(os.path.join(folder or "", "agentx", "**", "profile_export_aiperf.json"), recursive=True))
    if not paths:
        return {}
    d = read_json(paths[-1])
    out = {"completed": _aiperf(d, "request_count"), "duration": _aiperf(d, "benchmark_duration", unit="s"),
           "request_throughput": _aiperf(d, "request_throughput"),
           "output_throughput": _aiperf(d, "output_token_throughput"),
           "total_token_throughput": _aiperf(d, "total_token_throughput"),
           "mean_ttft_ms": _aiperf(d, "time_to_first_token", unit="ms"),
           "median_ttft_ms": _aiperf(d, "time_to_first_token", "p50", "ms"),
           "p90_ttft_ms": _aiperf(d, "time_to_first_token", "p90", "ms"),
           "mean_itl_ms": _aiperf(d, "inter_token_latency", unit="ms"),
           "median_tpot_ms": _aiperf(d, "inter_token_latency", "p50", "ms"),
           "median_e2el_ms": _aiperf(d, "request_latency", "p50", "ms"),
           "p99_e2el_ms": _aiperf(d, "request_latency", "p99", "ms"),
           "interactivity": _aiperf(d, "output_token_throughput_per_user"),
           "median_interactivity": _aiperf(d, "output_token_throughput_per_user", "p50"),  # InferenceX publishes it
           "isl_mean": _aiperf(d, "input_sequence_length"), "osl_mean": _aiperf(d, "output_sequence_length"),
           "benchmark": "agentx"}  # whose interactivity this is (auto/report.py)
    if out["completed"] is not None:
        out["completed"] = int(out["completed"])
    if gpus and out["output_throughput"] is not None:
        out["output_throughput_per_gpu"] = out["output_throughput"] / gpus
    return {k: v for k, v in out.items() if v is not None}


@dataclass
class Experiment:
    path: str
    runs: List[Run] = field(default_factory=list)
    meta: Dict = field(default_factory=dict)  # experiment.json without its runs
    server_config: Dict = field(default_factory=dict)  # MLPerf layout only
    bench_config: Dict = field(default_factory=dict)

    # ---- opening -------------------------------------------------------------------------------------------------
    @classmethod
    def open(cls, path=None):
        """The experiment in `path` (absolute, or relative to the cwd or the repository); None: the latest."""
        exp = cls(path=layout.resolve(argparse.Namespace(experiment_path=path), quiet=bool(path)))
        js = os.path.join(exp.path, "experiment.json")
        if os.path.isfile(js):
            try:
                d = read_json(js)
                exp.runs = [Run(**r) for r in d.pop("runs", [])]
            except (ValueError, TypeError, AttributeError) as e:  # not JSON, or runs that are not Run records
                raise InputError(f"{js}: not an experiment record ({type(e).__name__}: {e})") from None
            exp.meta = d
        else:
            exp.runs = read_manifest(os.path.join(exp.path, "manifest.txt"))
        # MLPerf experiments snapshot their configs (both layouts)
        exp.server_config = _load_yaml(os.path.join(exp.path, "configs", "server_config.yaml"))
        exp.bench_config = _load_yaml(os.path.join(exp.path, "configs", "bench_config.yaml"))
        return exp

    @property
    def name(self):
        return os.path.basename(self.path)

    @property
    def data_path(self):
        """Where the experiment's big kernel artifacts go (Lustre): experiment.json's data_path, else its layout's."""
        return self.meta.get("data_path") or layout.big_dir_for(self.path)

    def big_dir(self, *parts, create=True):
        path = os.path.join(self.data_path, *parts)
        if create:
            os.makedirs(path, exist_ok=True)
        return path

    # ---- runs and profiles ---------------------------------------------------------------------------------------
    def run(self, run_id=None):
        """The run with this id, or the first profiled run (the first run when none was profiled)."""
        if run_id:
            for r in self.runs:
                if r.run_id == run_id:
                    return r
            raise KeyError(f"no run {run_id} in {self.path} (runs: {', '.join(r.run_id for r in self.runs)})")
        profiled = [r for r in self.runs if r.profile]
        if not (profiled or self.runs):
            raise ValueError(f"{self.path} has no runs")
        return (profiled or self.runs)[0]

    def profile_dir(self, run_id, replica="replica-0"):
        return os.path.join(self.path, "profiling", run_id, replica)

    def ref_kernels(self, run_id=None, replica="replica-0", phase=None):
        """The profiler's ref_kernels.json (each kernel with its `profile` key) for one run and replica; with a phase
        (prefill / decode), that phase's top kernels from `profiling phases`."""
        run = self.run(run_id)
        name = f"ref_kernels_{phase}.json" if phase else "ref_kernels.json"
        path = os.path.join(self.profile_dir(run.run_id, replica), name)
        if not os.path.isfile(path):
            cmd = "phases" if phase else "report"
            raise FileNotFoundError(f"{path} is missing: run `profiling {cmd} -e {self.path}` first")
        return read_json(path)

    def profile_json(self, run_id=None, replica="replica-0"):
        run = self.run(run_id)
        return read_json(os.path.join(self.profile_dir(run.run_id, replica), "profile.json"))

    # ---- load the benchmark ran ----------------------------------------------------------------------------------
    @property
    def concurrency(self) -> Optional[int]:
        if self.meta:
            c = (self.run().bench or {}).get("concurrency")
            return int(c) if c is not None else None
        c = layout.mlperf_concurrency(self.server_config, self.bench_config)
        return int(c) if c is not None else None

    @property
    def mode(self):
        """"latency" for single-stream / low-concurrency benchmarks, "throughput" otherwise (offline is throughput)."""
        launch = self.server_config.get("launch") or {}
        if launch.get("scenario") == "offline":
            return "throughput"
        c = self.concurrency
        return "latency" if c is not None and c <= LATENCY_MAX_CONCURRENCY else "throughput"

    # ---- stage outputs -------------------------------------------------------------------------------------------
    def stage_dir(self, stage, *parts, create=True):
        path = os.path.join(self.path, stage, *parts)
        if create:
            os.makedirs(path, exist_ok=True)
        return path

    def state(self):
        """state.json: each stage that ran, when and with what inputs ({} before the first)."""
        return state_of(self.path)

    def record_stage(self, stage, **info):
        """state.json: when each stage last ran, with what inputs and where from (`provenance`). A record another
        invocation left (an earlier run or resume) moves to the stage's `previous` list rather than being lost; one
        this process wrote is updated in place (the A/B pairs and trials record each step). `previous` holds each
        earlier invocation's last record as it was: a resumed stage that adds to a list (ab, suggest_trials) repeats
        its earlier items, so the current record is the whole of it."""
        path = os.path.join(self.path, "state.json")
        state = read_json(path, {})
        rec = dict(info, finished=time.strftime("%Y-%m-%dT%H:%M:%S"), provenance=provenance())
        old = state.get(stage)
        if old:
            previous = old.pop("previous", [])
            if (old.get("provenance") or {}).get("invocation") != rec["provenance"]["invocation"]:
                previous.append(old)
            if previous:
                rec["previous"] = previous
        state[stage] = rec
        write_json(path, state)
        return path


MAIN_REPORT = "MAIN_REPORT.md"


def append_main_report(exp_path, title, lines, links=(), summary=False):
    """One entry in engines/krai_gentic/MAIN_REPORT.md, the log of every run, suggestion and auto report: a heading
    (time, what, the experiment), a few lines, and links to the experiment's own reports. Inside gentic-auto
    ($GENTIC_AUTO set) only its summary (summary=True) is written: one entry per auto run."""
    if os.environ.get("GENTIC_AUTO") and not summary:
        return None
    from .paths import ENGINES_DIR
    path = os.path.join(ENGINES_DIR, MAIN_REPORT)
    os.makedirs(ENGINES_DIR, exist_ok=True)
    new = not os.path.isfile(path)
    rel = lambda p: os.path.relpath(p, ENGINES_DIR)  # noqa: E731
    entry = [f"\n## {time.strftime('%Y-%m-%d %H:%M')} · {title} · `{rel(exp_path)}`\n"] + [f"- {x}" for x in lines]
    if links:
        entry.append("- " + " · ".join(f"[{os.path.basename(p)}]({rel(p)})" for p in links if os.path.exists(p)))
    with open(path, "a", encoding="utf-8") as f:
        if new:
            f.write("# gentic: every run, suggestion and auto report (newest last)\n\nEach entry links the "
                    "experiment's own reports.\n")
        f.write("\n".join(entry) + "\n")
    return path


def write_experiment(path, runs: List[Run], **meta):
    """Write (or rewrite) experiment.json: {"version", "data_path", meta..., "runs": [Run fields]}."""
    os.makedirs(path, exist_ok=True)
    meta.setdefault("data_path", layout.big_dir_for(path))
    return write_json(os.path.join(path, "experiment.json"),
                      dict({"version": SCHEMA_VERSION}, **meta, runs=[asdict(r) for r in runs]))


def read_manifest(path):
    """The runs of an older experiment's manifest.txt (one `run_id<TAB>command` line per run); InputError when a line
    is not one."""
    runs = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line.strip():
                continue
            try:
                run_id, cmd = line.split("\t", 1)
                tokens = shlex.split(cmd)
                args = tokens[2:] if len(tokens) > 1 and tokens[1].endswith(".sh") else tokens[1:]
                if len(args) <= ARG["env_count"]:
                    raise InputError(f"{path}: {run_id} has {len(args)} arguments, expected more than "
                                     f"{ARG['env_count']}: has the param_search script interface changed?")
                n_env = int(args[ARG["env_count"]])
            except InputError:
                raise
            except ValueError as e:  # no tab, unbalanced quotes, a count that is not a number
                raise InputError(f"{path}:{n}: not a manifest line ({e})") from None
            start = ARG["env_count"] + 1
            runs.append(Run(run_id=run_id, model=args[ARG["model"]], envs=args[start:start + n_env],
                            vllm_args=args[start + n_env:], profile=args[ARG["profile"]] == "true",
                            bench_results=args[ARG["bench_results"]], profiles_dir=args[ARG["profiles_dir"]],
                            vllm_image=args[ARG["vllm_image"]], data_folder=args[ARG["data_folder"]],
                            server_gpus=int(args[ARG["gpus_per_server"]]),
                            patch=args[ARG["patch"]] if args[ARG["patch"]] not in NO_PATCH else None))
    return runs


def _load_yaml(path):
    if not os.path.isfile(path):
        return {}
    import yaml
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def write_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
        f.write("\n")
    os.replace(tmp, path)
    return path


_REQUIRED = object()


@functools.lru_cache(maxsize=None)
def _invocation():
    """What stays the same for one process: its id, host, Slurm job, cluster, the commit of the gentic checkout this
    code runs from and whether it had uncommitted changes (tracked files), and the Claude Code session driving it
    (expert mode). Taken once, when first asked (gentic-auto asks at its start); a field it cannot tell is None: a
    record must never fail because of its provenance."""
    from .paths import _checkout
    from .platforms import cluster

    def git(*args):  # None where there is no git or no checkout (an installed wheel, a container)
        try:
            proc = subprocess.run(["git", "--no-optional-locks", "-C", _checkout, *args], capture_output=True,
                                  text=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            return None
        return proc.stdout.strip() if proc.returncode == 0 else None
    try:
        site = cluster().name
    except Exception:  # noqa: BLE001 - an unknown $GENTIC_CLUSTER stops the steps that need it, not this record
        site = os.environ.get("GENTIC_CLUSTER")
    host = socket.gethostname()
    dirty = git("status", "--porcelain", "--untracked-files=no")
    return {"invocation": f"{host}:{os.getpid()}:{time.time():.0f}", "host": host,
            "slurm_job": os.environ.get("SLURM_JOB_ID"), "cluster": site,
            "gentic_commit": git("rev-parse", "HEAD"), "gentic_dirty": None if dirty is None else bool(dirty),
            "claude_session": os.environ.get("CLAUDE_CODE_SESSION_ID")}


def provenance():
    """Where and from what a record was written, for reading long after the run (the knowledge base's own-runs
    stream): the invocation's fields and the time in UTC."""
    return dict(_invocation(), utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))


def state_of(exp_path):
    """The state.json of an experiment folder ({} before its first stage; Experiment.state)."""
    return read_json(os.path.join(exp_path, "state.json"), {})


def read_json(path, default=_REQUIRED):
    """A JSON file's data; `default` when given and the file is missing (else FileNotFoundError)."""
    if default is not _REQUIRED and not os.path.isfile(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)
