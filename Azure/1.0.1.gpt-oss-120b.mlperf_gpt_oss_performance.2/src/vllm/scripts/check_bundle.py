"""Build a submission bundle from finished run folders with the submission CLI's own builder, then run
the checker on it. Nothing is uploaded. Run it with the python of a venv that has
endpoints-submission-cli installed (see README.md), after write_disclosures.py.

Usage: <venv>/bin/python scripts/check_bundle.py <run_folder> [<run_folder> ...]
       (after scripts/write_disclosures.py; the venv: python3 -m venv ~/subcli && ~/subcli/bin/pip install -U endpoints-submission-cli)

With only some points of the curve, the curve-level rules (point count, region coverage, accuracy
coverage, Offline present) still fail; they are listed on the last line, apart from the point's own
findings.
"""

import json
import os
import subprocess
import sys
import tarfile
import tempfile
import warnings
from pathlib import Path

from endpoints_submission_cli.submissions.builder import build_submission_folder

CURVE = {"point-count", "ultra-low-concurrency-coverage", "low-concurrency-coverage", "med-concurrency-coverage",
         "high-concurrency-coverage", "accuracy-coverage", "accuracy-present", "offline-point-present",
         "offline-ordering"}
folders = [Path(p).resolve() for p in sys.argv[1:]]
if not folders:
    sys.exit(__doc__)
for f in folders:
    missing = [n for n in ("point.yaml", "system_desc.json", "system_power.json", "performance/result_summary.json",
                           "src/vllm/README.md", "documentation/software_disclosure.md") if not (f / n).exists()]
    if missing:
        sys.exit(f"{f}: missing {', '.join(missing)}; run scripts/write_disclosures.py first")

with tempfile.TemporaryDirectory() as tmp:
    archives = []
    for i, f in enumerate(folders):
        a = Path(tmp) / f"run{i}.tar.gz"
        with tarfile.open(a, "w:gz") as tar:          # events.jsonl never goes into the bundle
            tar.add(f, arcname=f.name, filter=lambda ti: None if ti.name.endswith("events.jsonl") else ti)
        archives.append((f"local-{i}-{f.name}", a))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        org = build_submission_folder(archives, "standardized", "available", Path(tmp) / "prebuilt")
    for w in caught:
        note = (" (expected when points use different TP: the builder takes only the organization and system name"
                " from the first run; each point keeps its own system_desc.json)"
                if "inconsistent system_info" in str(w.message) else "")
        print(f"builder: {w.message}{note}")
    cli = Path(sys.executable).with_name("endpoints-submission-cli")
    out = subprocess.run([str(cli), "check-submission", str(org), "-j"], capture_output=True, text=True)
    version = subprocess.run([str(cli), "--version"], capture_output=True, text=True).stdout.strip()
    try:
        results = json.loads(out.stdout)["results"]
    except (json.JSONDecodeError, KeyError):
        sys.exit(f"checker output not readable:\n{out.stdout[-2000:]}\n{out.stderr[-2000:]}")
    tree = sorted(str(p.relative_to(org)) for p in org.rglob("*") if p.is_file())

print(f"{version}; bundle files:")
for t in tree:
    print("  ", t)
point = [r for r in results if r["severity"] in ("error", "warning") and r["rule"] not in CURVE]
curve = sorted({r["rule"] for r in results if r["severity"] == "error" and r["rule"] in CURVE})
print(f"{sum(r['severity'] == 'info' for r in results)} checks passed, including:")
for r in results:
    if r["severity"] == "info" and r["rule"] in ("accuracy-gate", "offline-ordering", "point-duration", "steady-state-basis",
                                                 "maximal-engagement", "system-description-consistency", "seed-set-adoption"):
        print(f"  ok {r['rule']}: {r.get('message', '')}")
for r in point:
    print(f"  {r['severity'].upper()} {r['rule']}: {r.get('message', '')}")
print(f"Curve-level errors (expected until every point exists): {', '.join(curve) or 'none'}")
sys.exit(1 if any(r["severity"] == "error" for r in point) else 0)
