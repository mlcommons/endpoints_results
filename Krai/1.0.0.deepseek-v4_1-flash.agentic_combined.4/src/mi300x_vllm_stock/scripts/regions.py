#!/usr/bin/env python3
"""Plan and check the Pareto points of an MLPerf Endpoints agentic submission.

    ./regions.py --cmax 64 --points 1,2,4,8,16,32,64
    ./regions.py --cmax 64 --cmin-override 4 --points 1,4,6,12,24,40,64
    ./regions.py --cmax 64 --points 1,2,4,8,16,32,64 --mandatory 1,4,16,32

Prints the region boundaries (rules §5.4-5.5), assigns each point a region,
names the four mandatory points (the ones that need SWE-bench accuracy), and
reports the minimum steady-state duration each point must reach (rules §6.2).
Exits non-zero if the plan breaks a rule it can check.
"""

import argparse
import math
import sys

MIN_POINTS = 7
MAX_POINTS = 32
CMIN_RANGE = (1, 32)


def boundaries(cmin: int, cmax: int) -> dict[str, tuple[int, int]]:
    interval = math.log2(cmax - cmin) / 3
    low_end = round(cmin + 2**interval)
    med_end = round(cmin + 2 ** (2 * interval))
    return {
        "ultra_low": (1, cmin),
        "low": (cmin + 1, low_end),
        "medium": (low_end + 1, med_end),
        "high": (med_end + 1, cmax),
    }


def region_of(conc: int, bounds: dict[str, tuple[int, int]]) -> str | None:
    for name, (lo, hi) in bounds.items():
        if lo <= conc <= hi:
            return name
    return None


def min_duration_s(conc: int) -> int:
    return 600 if conc <= 32 else 2400


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cmax", type=int, required=True, help="declared max_supported_concurrency")
    ap.add_argument("--points", required=True, help="comma-separated concurrencies")
    ap.add_argument("--cmin-override", type=int, help="c_min_override from system_desc.json")
    ap.add_argument("--mandatory", help="the four mandatory points, one per region (default: first point in each)")
    args = ap.parse_args()

    points = sorted(int(p) for p in args.points.split(","))
    problems = []
    if len(set(points)) != len(points):
        problems.append("concurrencies must be distinct (§5.3)")
    if not MIN_POINTS <= len(points) <= MAX_POINTS:
        problems.append(f"need {MIN_POINTS}-{MAX_POINTS} points, got {len(points)} (§5.3, §5.6)")

    cmin = args.cmin_override if args.cmin_override is not None else points[0]
    if not CMIN_RANGE[0] <= cmin <= CMIN_RANGE[1]:
        problems.append(f"C_min {cmin} outside [1, 32] (§5.4)")
    if args.cmin_override is not None and args.cmin_override not in points:
        problems.append("c_min_override must equal a submitted point's concurrency (§5.4)")
    if args.cmax <= 32:
        problems.append("C_max must exceed 32 (§5.5)")
    if max(points) > math.ceil(1.1 * args.cmax):
        problems.append(f"point {max(points)} beyond ceil(1.1 x C_max) = {math.ceil(1.1 * args.cmax)} (§5.4)")

    bounds = boundaries(cmin, args.cmax)
    print(f"C_min {cmin}, C_max {args.cmax}")
    for name, (lo, hi) in bounds.items():
        print(f"  {name:9} {lo:>5} .. {hi}")

    mandatory: dict[str, int] = {}
    if args.mandatory:
        for p in (int(x) for x in args.mandatory.split(",")):
            name = region_of(p, bounds)
            if p not in points or name is None:
                problems.append(f"mandatory point {p} is not a submitted point inside C_max")
            elif name in mandatory:
                problems.append(f"two mandatory points in the {name} region")
            else:
                mandatory[name] = p
    else:
        if cmin in points:
            mandatory["ultra_low"] = cmin
        for name in ("low", "medium", "high"):
            inside = [p for p in points if region_of(p, bounds) == name]
            if inside:
                mandatory[name] = inside[0]
    for name in bounds:
        if name not in mandatory:
            problems.append(f"no mandatory point in the {name} region (§5.3)")

    print("\n  conc  region      role              min steady-state")
    for p in points:
        region = region_of(p, bounds) or "beyond C_max (margin)"
        role = "MANDATORY (+SWE-bench)" if p in mandatory.values() else "submitter's choice"
        print(f"  {p:>4}  {region:10}  {role:22}  {min_duration_s(p)} s")

    if problems:
        print("\nPLAN INVALID:")
        for msg in problems:
            print(f"  - {msg}")
        return 1
    print("\nplan OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
