#!/usr/bin/env python3
"""Run the OFFICIAL MLCommons checker on a submission tree, offline (no PRISM token needed).

Builds the PRISM bundle with the submission CLI's own builder (endpoints_submission_cli.submissions.builder,
exactly what `submissions create` uploads), then runs `submission_checker check` on it.

  uv run --project /home/hasith/mlperf_guidelines/endpoints-submission-cli \
      python scripts/official_check.py <tree> [--keep DIR] [--json OUT]

<tree> is a submission tree from scripts/prepare_submission.sh (runs/, shared/). events.jsonl and swe_bench_runs/ are left
out of the archives: the builder does not copy them into the bundle. Exit code = the checker's.
"""
import argparse
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from endpoints_submission_cli.submissions.builder import build_submission_folder

ap = argparse.ArgumentParser()
ap.add_argument("tree")
ap.add_argument("--keep", help="build the bundle here and keep it")
ap.add_argument("--json", help="write the checker's full JSON results here")
ap.add_argument("--division", default="standardized")
ap.add_argument("--availability", default="available")
a = ap.parse_args()
tree = Path(a.tree).resolve()
points = sorted((tree / "runs").glob("deepseek-v4_1-flash_C*"), key=lambda p: int(p.name.rsplit("_C", 1)[1]))
if not points:
    sys.exit(f"no point folders under {tree}/runs")

work = Path(a.keep) if a.keep else Path(tempfile.mkdtemp(prefix="official_check_"))
work.mkdir(parents=True, exist_ok=True)
skip = {"events.jsonl"}
archives = []
for p in points:
    arc = work / f"{p.name}.tar.gz"
    with tarfile.open(arc, "w:gz") as tf:
        tf.add(p, arcname=p.name, filter=lambda ti: None if Path(ti.name).name in skip or "/swe_bench_runs" in ti.name else ti)
    archives.append((p.name, arc))
org = build_submission_folder(archives, division=a.division, availability=a.availability, work_dir=work / "bundle",
                              shared_src_dirs=[tree / "shared" / "src"], shared_docs_dirs=[tree / "shared" / "docs"])
print(f"bundle: {org}", flush=True)
cmd = [sys.executable, "-c", "from submission_checker.cli import main; main()", "check", str(org)]
if a.json:
    cmd += ["--output", a.json]
sys.exit(subprocess.run(cmd).returncode)
