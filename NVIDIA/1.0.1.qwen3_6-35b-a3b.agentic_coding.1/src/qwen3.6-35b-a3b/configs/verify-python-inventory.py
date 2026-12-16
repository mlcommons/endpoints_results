#!/usr/bin/env python3
"""Capture or verify distributions visible through importlib.metadata."""

import argparse
import importlib.metadata
import json
from pathlib import Path
import re
import sys

def canonicalize_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def collect_inventory() -> dict[str, list[str]]:
    inventory: dict[str, list[str]] = {}
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata["Name"]
        if not name:
            raise ValueError("installed distribution has no Name metadata")
        version = distribution.version
        if not isinstance(version, str):
            raise ValueError(f"distribution {name!r} has no string Version metadata")
        inventory.setdefault(canonicalize_name(name), []).append(version)
    return dict(sorted(inventory.items()))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("expected", nargs="?", type=Path, help="compare against this inventory")
    action.add_argument("--capture", action="store_true", help="print the installed inventory")
    args = parser.parse_args()
    actual = collect_inventory()
    if args.capture:
        print(json.dumps(actual, indent=2))
        return 0

    expected: dict[str, list[str]] = json.loads(args.expected.read_text())
    differences = {
        name: {"expected": expected.get(name), "actual": actual.get(name)}
        for name in sorted(expected.keys() | actual.keys())
        if expected.get(name) != actual.get(name)
    }
    if differences:
        print(json.dumps(differences, indent=2), file=sys.stderr)
        return 1
    print(f"Matched {len(actual)} package names ({sum(map(len, actual.values()))} distributions)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
