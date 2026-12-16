"""Stage Qwen's measured Python package versions in the vLLM build context."""

import argparse
from datetime import datetime, timezone
import json
import re
import shutil
import subprocess
from pathlib import Path

CONFIGS = Path(__file__).resolve().parent
VR_COMMIT = "1af1c649355f747b7bd8aa6ed36446675f0ebc86"
# Versions in the measured vLLM stage before the Triton and Dynamo installs.
BEFORE_DYNAMO = {
    "googleapis-common-protos": "1.76.0",
    "pydantic": "2.14.3",
    "pydantic-core": "2.50.4",
    "triton": "3.8.0+gitc01b6774",
}


def source_date_epoch(revision: str, version: str) -> str:
    match = re.search(r"\+g([0-9a-f]+)\.d(\d{8})\.", version)
    if not match or not revision.startswith(match[1]):
        raise ValueError(f"vLLM version {version} does not identify commit {revision}")
    day = datetime.strptime(match[2], "%Y%m%d").replace(tzinfo=timezone.utc)
    return f"{int(day.timestamp())}\n"


def write_constraints(path: Path, versions: dict[str, str]) -> None:
    path.write_text("".join(f"{name}=={versions[name]}\n" for name in sorted(versions)))


def prepare(context: Path) -> None:
    revision = subprocess.check_output(["git", "-C", context, "rev-parse", "HEAD"], text=True).strip()
    requirements = context / "requirements"
    shutil.copyfile(CONFIGS / "rubin-torch-arm64-py312.lock", requirements / "rubin-torch-arm64-py312.lock")
    target = requirements / "qwen-lock"
    target.mkdir(exist_ok=True)
    shutil.copyfile(CONFIGS / "verify-python-inventory.py", target / "verify.py")
    inventory = target / "inventory.json"
    versions: dict[str, str] = {}
    if revision == VR_COMMIT:
        shutil.copyfile(CONFIGS / "vr-nvl72-python-inventory.json", inventory)
        measured: dict[str, list[str]] = json.loads(inventory.read_text())
        versions = {name: copies[0] for name, copies in measured.items()}
    else:
        # A public checkout can be reused for the GB300 build after building VR.
        inventory.unlink(missing_ok=True)
    write_constraints(target / "runtime.txt", versions)
    write_constraints(target / "pre-dynamo.txt", versions | BEFORE_DYNAMO if versions else {})
    (target / "source-date-epoch").write_text(source_date_epoch(revision, versions["vllm"]) if versions else "")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("context", type=Path, help="pinned vLLM git checkout")
    prepare(parser.parse_args().context)
