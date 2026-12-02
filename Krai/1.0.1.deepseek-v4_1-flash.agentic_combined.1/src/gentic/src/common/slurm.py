"""slurm: run a long command as a batch job on one of the cluster's GPU nodes (`--slurm`).

    benchmarking mlperf --default ... --slurm                        the cluster's sbatch arguments (clusters.yaml)
    gentic-auto --preset ... --slurm="-t 12:00:00 -p other_part"     these replace the defaults of the same option

The job runs the same command (without --slurm) from the repository, its output in the log the caller names.
"""
from __future__ import annotations

import shlex
import subprocess

from .paths import REPO_ROOT
from .platforms import cluster

# sbatch's short options and their long names, so `-t 2:00:00` replaces a default `--time=...` and the other way round
SHORT = {"-p": "--partition", "-t": "--time", "-N": "--nodes", "-n": "--ntasks", "-J": "--job-name", "-o": "--output",
         "-e": "--error", "-G": "--gpus", "-c": "--cpus-per-task", "-w": "--nodelist", "-A": "--account",
         "-q": "--qos", "-C": "--constraint", "-D": "--chdir"}


def add_argument(p):
    p.add_argument("--slurm", nargs="?", const="", metavar='"SBATCH ARGS"',
                   help="submit as a batch job (sbatch) with the cluster's arguments; given ones replace the defaults "
                        'of the same option, e.g. --slurm="-t 12:00:00 -p other_partition"')


def options(args):
    """sbatch arguments as [(option, [tokens])], each option by its long name."""
    out, i = [], 0
    while i < len(args):
        tok = args[i]
        if tok.startswith("--"):
            unit = [tok]
            if "=" not in tok and i + 1 < len(args) and not args[i + 1].startswith("-"):
                unit.append(args[i + 1])
            key = tok.split("=", 1)[0]
        elif tok.startswith("-") and len(tok) >= 2:
            unit = [tok] + ([args[i + 1]] if len(tok) == 2 and i + 1 < len(args) else [])
            key = SHORT.get(tok[:2], tok[:2])
        else:
            raise ValueError(f"sbatch argument {tok!r} is not an option")
        out.append((key, unit))
        i += len(unit)
    return out


def merge(defaults, extra):
    """The default sbatch arguments with those of `extra` replacing the defaults of the same option."""
    given = options(extra)
    keys = {k for k, _ in given}
    return [t for k, unit in options(defaults) if k not in keys for t in unit] + [t for _, unit in given for t in unit]


def submit(command, log, extra="", name=None):
    """sbatch the command (a list) on one node of the cluster; returns the job id."""
    args = merge(list(cluster().slurm), shlex.split(extra or ""))
    if name and not any(k == "--job-name" for k, _ in options(args)):
        args.append(f"--job-name={name}")
    cmd = ["sbatch", "--parsable", f"--output={log}", f"--error={log}", "--open-mode=append", f"--chdir={REPO_ROOT}",
           *args, "--wrap", shlex.join(command)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode:
        raise SystemExit(f"sbatch refused the job: {proc.stderr.strip() or proc.stdout.strip()}")
    return proc.stdout.strip()


def strip(argv):
    """argv without its --slurm option (the command the job runs)."""
    out, skip = [], False
    for i, tok in enumerate(argv):
        if skip:
            skip = False
            continue
        if tok == "--slurm":
            skip = i + 1 < len(argv) and not argv[i + 1].startswith("-")
            continue
        if tok.startswith("--slurm="):
            continue
        out.append(tok)
    return out
