#!/usr/bin/env python3
"""§5.4/§5.5 region boundaries and accuracy-band assignment, mirroring the official checker exactly.

Source of truth: endpoints-submission-cli submission_checker/models/regions.py `compute_regions` (banker's rounding via
round()) and checker.py `_derive_regions` (C_min = min(lowest submitted concurrency, 32) unless overridden). Kept stdlib-only
so finalize_point.sh and verify_submission.py can use it outside the CLI's environment. The official checker remains
authoritative (scripts/official_check.py runs it); this module only keeps our own files consistent with it.

  python3 scripts/regions.py <C_max> [<C_min>]          -> prints the bands
  python3 scripts/regions.py --label <C> <C_max> <C_min> <has_swe 0|1>   -> region label for a point
"""
import math
import sys

ULTRA_LOW_MAX = 32
BANDS = ("low_latency", "low_concurrency", "med_concurrency", "high_concurrency")


def compute_regions(c_max: int, c_min: int) -> dict:
    if not 1 <= c_min <= ULTRA_LOW_MAX:
        raise ValueError(f"C_min {c_min} outside 1..{ULTRA_LOW_MAX}")
    if c_max <= ULTRA_LOW_MAX:
        raise ValueError(f"C_max {c_max} must exceed {ULTRA_LOW_MAX}")
    interval = math.log2(c_max - c_min) / 3
    low_end = round(c_min + 2 ** interval)
    med_end = round(c_min + 2 ** (2 * interval))
    return {"low_latency": (1, c_min), "low_concurrency": (c_min + 1, low_end), "med_concurrency": (low_end + 1, med_end),
            "high_concurrency": (med_end + 1, c_max), "margin": (c_max + 1, math.ceil(1.10 * c_max))}


def derive_c_min(concurrencies) -> int:
    return min(min(concurrencies), ULTRA_LOW_MAX)


def band_of(c: int, regions: dict) -> str | None:
    """The accuracy band a concurrency falls in (the margin counts as high, as §5.4's +10 % allows)."""
    for name in BANDS:
        lo, hi = regions[name]
        if lo <= c <= hi:
            return name
    lo, hi = regions["margin"]
    return "high_concurrency" if lo <= c <= hi else None


def label(c: int, regions: dict, has_swe: bool) -> str:
    """point.yaml `region`: the band name for the band's accuracy (SWE-bench) point, submitters_choice otherwise."""
    b = band_of(c, regions)
    return b if (has_swe and b) else "submitters_choice"


if __name__ == "__main__":
    if sys.argv[1:2] == ["--label"]:
        c, cmax, cmin, swe = (int(x) for x in sys.argv[2:6])
        print(label(c, compute_regions(cmax, cmin), bool(swe)))
    else:
        cmax = int(sys.argv[1]); cmin = int(sys.argv[2]) if len(sys.argv) > 2 else ULTRA_LOW_MAX
        for k, (lo, hi) in compute_regions(cmax, cmin).items():
            print(f"{k:18s} {lo:5d} {hi:5d}")
