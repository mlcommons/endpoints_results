"""`benchmarking` command: the quick benchmark, the MLPerf harness and run ranking.

  benchmarking quick [--preset P] [--profile] [--add] [--patch] ...   a short benchmark of a small model (minutes)
  benchmarking mlperf --custom MODEL | --default MODEL SIZE SCENARIO PLATFORM MODE | --config SERVER BENCH
                      [--hyper-param-search] [--profile] [--patch DIR] [--slurm[=ARGS]] [--dry-run]
                                                                        the MLPerf Endpoints harness (hours)
  benchmarking rank --default MODEL SIZE SCENARIO PLATFORM MODE | -e EXP   rank the runs of an MLPerf search
  benchmarking image --src PATH [--full] [--tag T]                     build the serving image from a vLLM source

quick and mlperf take --image TAG, --image-src PATH or --pin NAME (default: the config's launch.vllm_pin, else nightly).
"""
import argparse
import os
import subprocess
import sys

from common import images, slurm
from common.paths import REPO_ROOT
from common.platforms import data_dir

HERE = os.path.dirname(os.path.abspath(__file__))


def mlperf(argv):
    """Prepare an MLPerf experiment (prepare_runs), then run its manifest here or submit it with sbatch."""
    from .prepare_runs import ConfigError
    try:
        return run_mlperf(argv)[1]
    except ConfigError as e:
        print(f"benchmarking mlperf: bad config: {e}", file=sys.stderr)
        return 2


def run_mlperf(argv):
    """`benchmarking mlperf ARGV`; returns (the experiment folder, exit code). A config that cannot run as given raises
    prepare_runs.ConfigError, naming the config."""
    from .prepare_runs import ConfigError, prepare
    from .quick import overlay_dir
    p = argparse.ArgumentParser(prog="benchmarking mlperf", description=mlperf.__doc__)
    g = p.add_argument_group("configs (one of)")
    g.add_argument("--custom", metavar="MODEL", help="configs/server_configs/mlperf_<MODEL>_custom.yaml")
    g.add_argument("--default", nargs=5, metavar=("MODEL", "SIZE", "SCENARIO", "PLATFORM", "MODE"),
                   help="a predefined search or evaluation config")
    g.add_argument("--config", nargs=2, metavar=("SERVER_YAML", "BENCH_YAML"), help="explicit configs (reproduction)")
    p.add_argument("--engine", help="vllm or sglang ($GENTIC_ENGINE; default: the config's launch.engine, else vllm); "
                                    "a vLLM config runs on sglang while its flags translate (common.engines)")
    slurm.add_argument(p)
    p.add_argument("--dry-run", action="store_true", help="print the signature and the run commands only")
    p.add_argument("--hyper-param-search", action="store_true",
                   help="every combination of the config's var_params (search configs: the grid; eval configs: the "
                        "points); without it, one run with the first value of each")
    p.add_argument("--profile", action="store_true",
                   help="record a trace with the platform's trace tool (nsys on NVIDIA, rocprofv3 on AMD), of "
                        "launch.profile_window when the config has one")
    p.add_argument("--patch", metavar="DIR",
                   help="serve a kernel patch (the folder `kernels patch` writes, e.g. EXP/kernels/patch) over the "
                        "image's vLLM; the experiment's signature gets patch_k<hash>")
    images.add_arguments(p)
    args = p.parse_args(argv)
    if sum(bool(x) for x in (args.custom, args.default, args.config)) != 1:
        p.error("give exactly one of --custom, --default, --config")
    which = " ".join(args.config) if args.config else f"--custom {args.custom}" if args.custom else \
        f"--default {' '.join(args.default)}"
    config = args.config and [os.path.abspath(c) for c in args.config]
    try:
        exp, commands = prepare(args.custom, args.default, config,
                                dry_run=args.dry_run, image=args.image, image_src=args.image_src, profile=args.profile,
                                patch=overlay_dir(args.patch), hyper_param_search=args.hyper_param_search,
                                engine=args.engine, pin=args.pin)
    except ConfigError as e:
        raise ConfigError(f"{which}: {e}") from None
    except (ValueError, KeyError, FileNotFoundError, NotImplementedError) as e:  # flags, pins, var_params, files
        raise ConfigError(f"{which}: {e.args[0] if isinstance(e, KeyError) and e.args else e}") from None
    if args.dry_run:
        for run_id, cmd in commands:
            print(f"{run_id}: {' '.join(cmd)}")
        return exp, 0
    manifest, log = os.path.join(exp, "manifest.txt"), os.path.join(exp, "logs", "exec.log")
    run = [os.path.join(exp, "execute_runs.sh"), manifest]
    # The harness scripts read these (fallbacks: the HPE values)
    os.environ.setdefault("GENTIC_REPO_ROOT", REPO_ROOT)
    os.environ.setdefault("GENTIC_DATA_DIR", data_dir())
    if args.slurm is not None:
        job = slurm.submit(["bash", *run], log, args.slurm, name="gentic-mlperf")
        print(f"submitted job {job}: {exp} (log {log})")
        return exp, 0
    print(f"running {len(commands)} run(s) of {exp} (log {log})")
    with open(log, "a", encoding="utf-8") as f:
        rc = subprocess.call(["bash", *run], stdout=f, stderr=subprocess.STDOUT, cwd=REPO_ROOT)
    print(f"done (exit {rc}): {exp}")
    from common.experiment import Experiment, append_main_report
    done = Experiment.open(exp).runs
    append_main_report(exp, "benchmarking mlperf", [
        f"run {r.run_id}: " + (f"{r.results().get('output_throughput', 0):,.1f} output tok/s, median TPOT "
                               f"{r.results().get('median_tpot_ms', 0):.2f} ms" if r.results() else "no results")
        for r in done] + ([f"exit {rc}"] if rc else []),
        links=[os.path.join(r.bench_results, "report.txt") for r in done])
    return exp, rc


def image(argv):
    """Build the serving image from a local vLLM source folder (common.images); prints its tag."""
    p = argparse.ArgumentParser(prog="benchmarking image", description=image.__doc__)
    p.add_argument("--src", required=True, help="the vLLM source folder")
    p.add_argument("--full", action="store_true",
                   help="build everything with the source's own docker/Dockerfile (hours; default: its vllm/ Python "
                        "package over the platform's serving image, minutes)")
    p.add_argument("--tag", help="image tag (default: gentic-vllm:<source state>)")
    args = p.parse_args(argv)
    print(images.build(args.src, full=args.full, tag=args.tag))
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if argv else 2
    cmd, rest = argv[0], argv[1:]
    if cmd == "quick":
        from . import quick
        return quick.main(rest)
    if cmd == "mlperf":
        return mlperf(rest)
    if cmd == "image":
        return image(rest)
    if cmd == "rank":
        from . import rank_runs
        return rank_runs.main(rest)
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
