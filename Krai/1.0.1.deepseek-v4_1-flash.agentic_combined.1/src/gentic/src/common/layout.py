"""layout: what an experiment is called and where its files go, for every kind of benchmark.

An experiment is `<signature>/experiment_N`. The signature names the configuration; N counts the times it ran.
Two kinds:

  mlperf   the MLPerf Endpoints harness (prepare_runs.py); the signature comes from the server / bench configs:
           custom__M_dsv41f__BS_short__SC_endpoints__P_nvidia__C_512__vanilla__param_eval
  quick    `benchmarking quick`; the signature comes from the preset and its overrides:
           quick__M_qwen3.6-35b-a3b__P_nvidia__C_64   (+ __<hash> when --set / --env / load flags change it)

Where the files go (Layout):

  engines   engines/krai_gentic/<kind>/runs/<signature>/experiment_N     summaries, in the repository
  results   <data>/results/<kind>/<signature>/experiment_N               benchmark outputs (MLPerf: per run)
  profiles  MLPerf: <data>/multireplica_profiles/<signature>/experiment_N/profiles_multireplica
            quick:  <results>/profiles                                    traces, per run and replica
  big       <data>/gentic/<kind>/<signature>/experiment_N                 kernel work: vLLM copies, builds, ...

Every command picks an experiment the same way (add_arguments + resolve): -e PATH, or the flags that made it
(--custom / --default / --config, or --preset with its overrides) and -n N (default: the latest N of that
signature), or nothing: the experiment changed last.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass

from .paths import BENCH_CONFIGS, ENGINES_DIR, REPO_ROOT
from .platforms import cluster, data_dir

# prefix of the signatures of predefined MLPerf configs (and of reproductions): the submission they are for. v1.0.1 is
# our second Endpoints submission under the v1.0 rules; the first one's experiments stay under v1.0.0
MLPERF_VERSION = "v1.0.1"
SERVER_CONFIGS = os.path.join(BENCH_CONFIGS, "server_configs")
BENCH_CONFIG_DIR = os.path.join(BENCH_CONFIGS, "bench_configs")
QUICK_PRESETS = os.path.join(BENCH_CONFIGS, "quick.yaml")
QUICK_LOAD = ("concurrency", "num_prompts", "input_len", "output_len")


def slug(value):
    if isinstance(value, float):
        value = format(value, "g").replace(".", "p")
    else:
        value = str(value).lower()
    return re.sub(r"[^a-z0-9_-]+", "-", value).strip("-")


def _yaml(path):
    import yaml
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ------------------------------------------------------------------------------------------------- signatures
def load_mlperf(custom=None, default=None, config=None, engine=None):
    """The MLPerf configs a selection names: {server_config, bench_config, bench_kind, platform, mode, version, custom,
    repro, engine}. custom = MODEL; default = (MODEL, SIZE, SCENARIO, PLATFORM, MODE); config = (SERVER_YAML,
    BENCH_YAML). bench_kind: profile (the small profiling bench) or benchmark (a short or long run). engine: --engine
    (common.engines; the config's launch.engine is the engine its flags are written for)."""
    from .engines import name_of
    if config:
        server, bench = (_yaml(p) for p in config)
        # explicit configs reproduce a submitted one (repro_<version>), unless launch.repro is false: one of this
        # round's own configs, filed under <version>__ like the predefined ones
        repro = (server.get("launch") or {}).get("repro", True)
        if not isinstance(repro, bool):
            raise ValueError(f"{config[0]}: launch.repro is {repro!r}: true or false")
        return dict(server_config=server, bench_config=bench, bench_kind=bench_kind(bench),
                    platform=_platform_of(server), mode="eval", version=MLPERF_VERSION, custom=False, repro=repro,
                    model=None, engine=name_of(server, engine))
    if custom:
        model, mode, version = custom, "eval", None
        server = _yaml(os.path.join(SERVER_CONFIGS, f"mlperf_{model}_custom.yaml"))
        platform = _platform_of(server)
    else:
        model, size, scenario, platform, mode = default
        version = MLPERF_VERSION
        server = _yaml(os.path.join(SERVER_CONFIGS, f"mlperf_{model}_{size}_{scenario}_{platform}_{mode}.yaml"))
    launch = server["launch"]
    bench_type = "profile_" if launch["profile"] else "short_" if launch["bench_size"] == "short" else "long_"
    bench = _yaml(os.path.join(BENCH_CONFIG_DIR, f"mlperf_{model}_{bench_type}{launch['scenario']}.yaml"))
    return dict(server_config=server, bench_config=bench, bench_kind="profile" if launch["profile"] else "benchmark",
                platform=platform, mode=mode, version=version, custom=bool(custom), repro=False, model=model,
                engine=name_of(server, engine))


# A bench issuing at most this many trajectories (Endpoints) or samples is the small profiling bench: minutes
PROFILE_BENCH_MAX_REQUESTS = 100


def bench_requests(bench_config):
    """How many trajectories (Endpoints: datasets[].agentic_inference) or samples (settings.runtime) a bench issues,
    or None when it does not say."""
    n = sum(int(((d or {}).get("agentic_inference") or {}).get("num_trajectories_to_issue") or 0)
            for d in bench_config.get("datasets") or [] if (d or {}).get("type", "performance") == "performance")
    n = n or int(((bench_config.get("settings") or {}).get("runtime") or {}).get("n_samples_to_issue") or 0)
    return n or None


def bench_kind(bench_config):
    """profile (the small profiling bench: minutes) or benchmark (a short or long run), from what a bench config
    issues: an explicit --config's file name says nothing. Profile when it issues at most PROFILE_BENCH_MAX_REQUESTS.
    (The VLM short and profile benches are the same size: chosen by --custom / --default, their kind comes from
    that choice.)"""
    n = bench_requests(bench_config)
    return "profile" if n is not None and n <= PROFILE_BENCH_MAX_REQUESTS else "benchmark"


def _platform_of(server_config):
    """The platform of a custom / explicit MLPerf config: its launch.platform, else the cluster's."""
    return (server_config.get("launch") or {}).get("platform") or cluster().platform


def mlperf_concurrency(server_config, bench_config):
    """The concurrency of an MLPerf or AgentX point: the server config's launch.target_concurrency, else the bench's
    load pattern's, else None."""
    launch = server_config.get("launch") or {}
    return launch.get("target_concurrency") or (
        (bench_config.get("settings") or {}).get("load_pattern") or {}).get("target_concurrency")


def mlperf_patch(launch):
    return "no_patch" if launch.get("patch_num") is None else str(launch["patch_num"])


def mlperf_signature(server_config, bench_config, platform, mode, version=None, custom=False, repro=False,
                     engine=None, **_):
    """The MLPerf harness's signature (unchanged since the first searches: their results are filed under it)."""
    launch = server_config["launch"]
    patch_num = mlperf_patch(launch)
    if launch.get("scenario") == "agentx":  # not an MLPerf version's benchmark (benchmarking/agentx.py)
        sig = "agentx__"
    elif repro:
        sig = f"repro_{version}__" if version else "repro__"
    elif custom:
        sig = "custom__"
    else:
        sig = f"{version}__"
    # an AgentX bench says its own size (one server config serves its short and long benches)
    size = bench_config.get("bench_size") or launch["bench_size"]
    sig += f"M_{launch['model_label']}__BS_{size}__SC_{launch['scenario']}__P_{platform}"
    if launch["scenario"] in ("endpoints", "agentx"):
        sig += f"__C_{mlperf_concurrency(server_config, bench_config)}"
    sig += "__vanilla" if patch_num == "no_patch" else f"__patch_{patch_num}"
    if launch.get("no_flag"):
        sig += "__no_flag"
    if launch.get("tag"):  # a variant of a config (e.g. an expert's trial): its own experiments, beside the others
        sig += f"__tag_{slug(str(launch['tag']))}"
    return sig + engine_suffix(engine or launch.get("engine")) + f"__param_{mode}"


def engine_suffix(engine):
    """Another engine than vLLM is part of a signature (vLLM's signatures stay as they were)."""
    return f"__E_{engine}" if engine and engine != "vllm" else ""


def flag_name(text):
    """A flag's name as configs write it: `--max-num-seqs` and `max-num-seqs` are max-num-seqs."""
    return str(text).strip().lstrip("-")


def parse_value(text):
    """A command-line value as YAML would read it: 128 -> int, true -> bool, {"a": 1} -> dict, else the string."""
    import yaml
    try:
        return yaml.safe_load(text) if text != "" else True
    except yaml.YAMLError:
        return text


def quick_config(preset, sets=(), envs=(), engine=None, **load):
    """The resolved quick configuration: {preset, model, engine, vllm_config (env, fixed_params, var_params), bench,
    overrides}. --set / --env / load flags and --engine change the experiment (and its signature)."""
    from .engines import name_of
    import copy
    presets = _yaml(QUICK_PRESETS)
    if preset not in presets:
        raise KeyError(f"unknown quick preset {preset!r} (in {QUICK_PRESETS}: {', '.join(presets)})")
    p = copy.deepcopy(presets[preset])
    vcfg = p["vllm_config"]
    vcfg.setdefault("env", {})
    vcfg.setdefault("fixed_params", {})
    bench, overrides = dict(p["bench"]), {}
    for kv in sets:
        k, _, v = kv.partition("=")
        vcfg["fixed_params"][flag_name(k)] = parse_value(v)
        overrides.setdefault("set", {})[flag_name(k)] = v
    for kv in envs:
        k, _, v = kv.partition("=")
        vcfg["env"][k] = v
        overrides.setdefault("env", {})[k] = v
    for k in QUICK_LOAD:
        if load.get(k) is not None and load[k] != bench[k]:
            bench[k] = load[k]
            if k != "concurrency":
                overrides[k] = load[k]
    run_engine, flag_engine = name_of(p, engine), p["launch"].get("engine", "vllm")
    return dict(preset=preset, model=p["launch"]["model"], vllm_config=vcfg, bench=bench, overrides=overrides,
                vllm_pin=p["launch"].get("vllm_pin") if run_engine == flag_engine else None,  # a pin of its engine
                engine=run_engine, flag_engine=flag_engine)


def quick_signature(preset, platform, concurrency, overrides=None, engine=None):
    sig = f"quick__M_{re.sub(r'[^A-Za-z0-9_.-]+', '-', preset)}__P_{platform}__C_{concurrency}" + engine_suffix(engine)
    if overrides:
        sig += "__" + hashlib.sha1(json.dumps(overrides, sort_keys=True).encode()).hexdigest()[:6]
    return sig


# ------------------------------------------------------------------------------------------------- paths
@dataclass
class Layout:
    kind: str           # mlperf | quick
    signature: str
    experiment: str     # experiment_N
    platform: str = None

    @property
    def data(self):
        return data_dir(self.platform)

    @property
    def engines(self):
        return os.path.join(ENGINES_DIR, self.kind, "runs", self.signature, self.experiment)

    @property
    def results(self):
        return os.path.join(self.data, "results", self.kind, self.signature, self.experiment)

    @property
    def profiles(self):
        if self.kind == "mlperf":
            return os.path.join(self.data, "multireplica_profiles", self.signature, self.experiment,
                                "profiles_multireplica")
        return os.path.join(self.results, "profiles")

    @property
    def big(self):
        return os.path.join(self.data, "gentic", self.kind, self.signature, self.experiment)

    @classmethod
    def from_path(cls, path):
        """The layout of an experiment folder under engines/ (None for a folder elsewhere)."""
        rel = os.path.relpath(os.path.abspath(path), ENGINES_DIR).split(os.sep)
        if len(rel) == 4 and rel[1] == "runs" and rel[0] in ("mlperf", "quick"):
            platform = re.search(r"__P_([a-z0-9]+)", rel[2])
            return cls(rel[0], rel[2], rel[3], platform.group(1) if platform else None)
        return None


def big_dir_for(path):
    """Where an experiment's big kernel files go: its Layout's, else <data>/gentic/other/<parent>/<name>."""
    lay = Layout.from_path(path)
    if lay:
        return lay.big
    path = os.path.abspath(path)
    return os.path.join(data_dir(), "gentic", "other", os.path.basename(os.path.dirname(path)), os.path.basename(path))


def claim_experiment(lustre_parent, local_parent, signature):
    """The first experiment_N free both on Lustre and in the repository, created on both (safe against concurrent
    claims: the Lustre mkdir is the lock)."""
    n = 0
    while True:
        name = f"experiment_{n}"
        os.makedirs(os.path.join(lustre_parent, signature), exist_ok=True)
        try:
            os.mkdir(os.path.join(lustre_parent, signature, name))             # the claim
        except FileExistsError:
            n += 1
            continue
        except PermissionError:
            raise SystemExit(f"{os.path.join(lustre_parent, signature)} belongs to someone else and is not writable: "
                             "give the config a launch.tag (its own signature)") from None
        try:
            os.makedirs(os.path.join(local_parent, signature, name))           # must also be new locally
            return name
        except FileExistsError:
            os.rmdir(os.path.join(lustre_parent, signature, name))             # give the number back
            n += 1


def claim(kind, signature, platform=None) -> Layout:
    lay = Layout(kind, signature, "", platform)
    name = claim_experiment(os.path.join(lay.data, "results", kind), os.path.join(ENGINES_DIR, kind, "runs"),
                            signature)
    return Layout(kind, signature, name, platform)


# ------------------------------------------------------------------------------------------------- selection
def add_arguments(p):
    """The experiment-selection flags every command takes."""
    g = p.add_argument_group("which experiment (default: the one changed last)")
    g.add_argument("-e", "--experiment-path", "--experiment_path", dest="experiment_path", metavar="PATH",
                   help="an experiment folder")
    g.add_argument("-n", "--experiment-number", dest="experiment_number", type=int, metavar="N",
                   help="experiment_N of the signature the flags below give (default: the one changed last)")
    g.add_argument("--custom", metavar="MODEL", help="MLPerf: configs/server_configs/mlperf_<MODEL>_custom.yaml")
    g.add_argument("--default", nargs=5, metavar=("MODEL", "SIZE", "SCENARIO", "PLATFORM", "MODE"),
                   help="MLPerf: a predefined search or evaluation config")
    g.add_argument("--config", nargs=2, metavar=("SERVER_YAML", "BENCH_YAML"), help="MLPerf: explicit configs")
    g.add_argument("--engine", help="the inference engine: vllm or sglang ($GENTIC_ENGINE; default: the config's "
                                    "launch.engine, else vllm); a vLLM config runs on sglang while its flags translate")
    g.add_argument("--preset", help="quick benchmark: a preset of configs/quick.yaml")
    g.add_argument("--set", action="append", default=[], metavar="FLAG=VALUE",
                   help="quick: a `vllm serve` flag of the experiment, e.g. --set max-num-seqs=128")
    g.add_argument("--env", action="append", default=[], metavar="KEY=VALUE", help="quick: a server env variable")
    for k in QUICK_LOAD:
        g.add_argument("--" + k.replace("_", "-"), type=int, help=f"quick: the benchmark's {k.replace('_', ' ')}")
    return g


def selection(args):
    """(kind, signature, platform, details) the selection flags name, or None when they name nothing."""
    if getattr(args, "custom", None) or getattr(args, "default", None) or getattr(args, "config", None):
        m = load_mlperf(args.custom, args.default, args.config, getattr(args, "engine", None))
        return "mlperf", mlperf_signature(**m), m["platform"], m
    if getattr(args, "preset", None) or args_set_quick(args):
        preset = args.preset or default_preset()
        q = quick_config(preset, args.set, args.env, getattr(args, "engine", None),
                         **{k: getattr(args, k, None) for k in QUICK_LOAD})
        plat = cluster().platform
        return "quick", quick_signature(preset, plat, q["bench"]["concurrency"], q["overrides"], q["engine"]), plat, q
    return None


def args_set_quick(args):
    return bool(getattr(args, "set", None) or getattr(args, "env", None)
                or any(getattr(args, k, None) is not None for k in QUICK_LOAD))


def default_preset():
    return next(iter(_yaml(QUICK_PRESETS)))


def experiments_of(kind, signature):
    """experiment_N folders of a signature, oldest first."""
    parent = os.path.join(ENGINES_DIR, kind, "runs", signature)
    names = [d for d in os.listdir(parent) if re.fullmatch(r"experiment_\d+", d)] if os.path.isdir(parent) else []
    return [os.path.join(parent, d) for d in sorted(names, key=lambda d: int(d.split("_")[1]))]


def latest(root=ENGINES_DIR):
    """The experiment folder (experiment.json or manifest.txt) under `root` changed last."""
    best = None
    for dirpath, dirs, files in os.walk(root):
        if "experiment.json" in files or "manifest.txt" in files:
            t = changed(dirpath)
            if best is None or t > best[0]:
                best = (t, dirpath)
            dirs[:] = []  # an experiment's subfolders hold no experiments
        else:
            dirs[:] = [d for d in dirs if not d.startswith(".")]
    if best is None:
        raise FileNotFoundError(f"no experiment under {root}: run `benchmarking quick` first")
    return best[1]


def is_experiment(path):
    return any(os.path.isfile(os.path.join(path, n)) for n in ("experiment.json", "manifest.txt"))


def resolve(args, quiet=False):
    """The experiment folder the selection flags name (see the module docstring)."""
    path = getattr(args, "experiment_path", None)
    if path:
        for cand in (path, os.path.join(REPO_ROOT, path)):
            if is_experiment(cand):
                return os.path.abspath(cand)
        raise FileNotFoundError(f"{path} is not an experiment folder (no experiment.json or manifest.txt)")
    sel = selection(args)
    if sel is None and getattr(args, "experiment_number", None) is not None:
        raise SystemExit("-n N needs the flags of the benchmark that made the experiment (e.g. --preset P or "
                         "--custom MODEL), or use -e PATH")
    if sel is None:
        path = latest()
        if not quiet:
            print(f"[experiment] the latest: {path}", flush=True)
        return path
    kind, sig, _, _ = sel
    found = [p for p in experiments_of(kind, sig) if is_experiment(p)]
    n = getattr(args, "experiment_number", None)
    if n is not None:
        found = [p for p in found if p.endswith(f"experiment_{n}")]
    if not found:
        raise FileNotFoundError(f"no {kind} experiment {sig}" + (f"/experiment_{n}" if n is not None else "")
                                + f" under {os.path.join(ENGINES_DIR, kind, 'runs')}: run the benchmark first")
    # numbers are claimed lowest-free first, so the newest is the one changed last (ties: the higher number)
    path = max(found, key=lambda p: (changed(p), int(p.rsplit("_", 1)[1])))
    if not quiet:
        print(f"[experiment] {path}", flush=True)
    return path


def changed(path):
    return max(os.path.getmtime(os.path.join(path, f)) for f in ("experiment.json", "manifest.txt", "state.json")
               if os.path.exists(os.path.join(path, f)))
