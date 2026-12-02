#!/usr/bin/env python3
"""Check one finished Endpoints agentic run against the DeepSeek-V4.1-Flash rules.

    ./check_point.py runs/C16-20261020-120000              # submitter's-choice point
    ./check_point.py runs/C32-20261020-120000 --mandatory  # also requires SWE-bench
    ./check_point.py runs/*  --summary                     # one line per run

Every check cites the rule it enforces. A run is OFFICIAL-VALID only if all
checks pass. VALID-4GPU means everything passes except maximal engagement
(one TP4 replica instead of two): a real measurement, not a submittable one. A
debug run (fewer trajectories or stop-early) is reported with its gate numbers
but always marked DEBUG. Exit status is 0 only when every run given is
official-valid.
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import yaml

DATASET_SIZE = 613
DATASET_SHA256 = "1beb24c882122df96571cf11b390acbea388944038bc55c78b891475459014ae"
RULESET = "mlperf-endpoints-v1.0-2026-10-C1-A"
INLINE_MIN = 0.5236
OSL_RANGE = (793.0, 970.0)
SWE_INSTANCES = 200
SAMPLING = {
    "temperature": 1.0,
    "top_k": 0,
    "top_p": 0.95,
    "max_new_tokens": 8192,
    "streaming": "on",
    "chat_template_kwargs": {"thinking": True, "reasoning_effort": "max"},
}
# Fields the client fills in itself; anything else in model_params is a forbidden extra (README §Sampling).
CLIENT_DEFAULTS = {"name", "tokenizer_name", "min_new_tokens", "skip_special_tokens"}


def min_duration_s(conc: int) -> int:
    return 600 if conc <= 32 else 2400


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tokenizer_ok(tok_dir: Path) -> bool:
    sums = tok_dir / "SHA256SUMS"
    if not sums.exists():
        return False
    for line in sums.read_text().splitlines():
        digest, name = line.split()
        if sha256(tok_dir / name) != digest:
            return False
    return True


class Report:
    def __init__(self) -> None:
        self.rows: list[tuple[bool, str, str]] = []

    def check(self, ok: bool, what: str, rule: str) -> None:
        self.rows.append((ok, what, rule))

    @property
    def passed(self) -> bool:
        return all(ok for ok, _, _ in self.rows)


def check_run(run: Path, mandatory: bool) -> tuple[Report, dict, bool]:
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    summary = json.loads((run / "performance" / "result_summary.json").read_text())
    acc_path = run / "accuracy" / "accuracy_results.json"
    accuracy = json.loads(acc_path.read_text()) if acc_path.exists() else {"accuracy_scores": []}
    r = Report()

    mp = cfg["model_params"]
    perf_ds = next(d for d in cfg["datasets"] if d["type"] == "performance")
    ai = perf_ds["agentic_inference"]
    conc = cfg["settings"]["load_pattern"]["target_concurrency"]
    trajectories = ai["num_trajectories_to_issue"]
    debug = ai["stop_issuing_on_first_user_complete"] or trajectories % DATASET_SIZE != 0

    # Workload definition
    for key, want in SAMPLING.items():
        r.check(mp.get(key) == want, f"model_params.{key} = {mp.get(key)!r} (want {want!r})", "README §Sampling")
    extras = set(mp) - set(SAMPLING) - CLIENT_DEFAULTS
    r.check(not extras, f"no extra sampling/thinking params {sorted(extras) or ''}", "README §Sampling")
    r.check(cfg["submission_ref"]["ruleset"] == RULESET, f"ruleset {cfg['submission_ref']['ruleset']}", "rules §9.1 seeds")
    r.check(ai["enable_salt"] is True, "enable_salt true", "README §Dataset Size")
    r.check(ai["inject_tool_delay"] is True, "inject_tool_delay true", "README §Dataset Size")
    r.check(not ai["stop_issuing_on_first_user_complete"], "stop_issuing_on_first_user_complete false", "README §Tail")
    r.check(trajectories % DATASET_SIZE == 0, f"{trajectories} trajectories, a multiple of 613", "README; rules §6.4")
    r.check(perf_ds["accuracy_config"]["eval_method"] == "agentic_inference_inline", "inline accuracy on", "README §Accuracy")
    r.check(sha256(Path(perf_ds["path"])) == DATASET_SHA256, "dataset SHA-256 matches", "README §Dataset")
    r.check(tokenizer_ok(Path(mp["tokenizer_name"])), "client tokenizer matches its SHA256SUMS", "rules §2.8")
    r.check(cfg["settings"]["load_pattern"]["type"] == "agentic_inference", "agentic load pattern", "rules §6.1")

    # Maximal engagement: replicas must fill the installed accelerators.
    provenance = run / "server_configs" / "provenance.txt"
    layout = re.search(r"layout: tp=(\d+) dp=(\d+) gpus_used=(\d+) gpus_installed=(\d+)",
                       provenance.read_text() if provenance.exists() else "")
    if layout:
        tp, dp, used, installed = map(int, layout.groups())
        r.check(dp == installed // tp, f"TP{tp} x DP{dp} = {used} of {installed} GPUs (need DP{installed // tp})",
                "rules §4.5.3")
    else:
        r.check(False, "server layout not recorded (run predates run_point.sh)", "rules §4.5.3")

    # Run completeness
    full = summary.get("output_sequence_lengths_full_run") or {}
    r.check(summary["complete"] is True and summary["state"] == "complete", f"report state {summary['state']}", "README §Tail")
    r.check(summary["n_samples_failed"] == 0 and summary["n_samples_dropped"] == 0,
            f"failed {summary['n_samples_failed']}, dropped {summary['n_samples_dropped']}", "rules §6.4")
    window_s = (summary.get("duration_ns") or 0) / 1e9
    r.check(window_s >= min_duration_s(conc), f"performance window {window_s:.0f} s >= {min_duration_s(conc)} s", "rules §6.2")

    # Accuracy gates
    osl_valid = bool(full) and full.get("n_turns_counted", 0) > 0 and not full.get("partial", True)
    osl = full["output_sequence_lengths"]["avg"] if osl_valid else None
    r.check(osl_valid, f"full-run OSL block valid (turns {full.get('n_turns_counted')}, partial {full.get('partial')})",
            "README §Tail")
    r.check(osl is not None and OSL_RANGE[0] <= osl <= OSL_RANGE[1],
            f"OSL per-turn mean {osl:.1f}" if osl is not None else "OSL per-turn mean missing", "README §Accuracy 793-970")
    scores = {s["dataset_name"]: s for s in accuracy["accuracy_scores"]}
    inline = scores.get("performance", {}).get("score")
    r.check(inline is not None and inline >= INLINE_MIN,
            f"inline accuracy {inline:.2%}" if inline is not None else "inline accuracy missing", "README §Accuracy >= 52.36%")
    swe = scores.get("swe_bench")
    if mandatory:
        r.check(swe is not None and swe.get("complete") and swe.get("unit_samples") == SWE_INSTANCES,
                f"SWE-bench present, {SWE_INSTANCES} instances" if swe else "SWE-bench missing", "rules §5.3")
    else:
        r.check(swe is None, "no SWE-bench entry at a submitter's-choice point", "rules §5.3")

    r.check(summary["n_samples_failed"] < summary["n_samples_issued"] * 0.01,
            f"server answered ({summary['n_samples_failed']} of {summary['n_samples_issued']} turns failed)", "rules §6.4")
    tpot_p90_ms = ((summary.get("tpot") or {}).get("percentiles") or {}).get("90.0", 0) / 1e6
    metrics = {
        "conc": conc,
        "trajectories": trajectories,
        "window_s": window_s,
        "inline": inline,
        "osl": osl,
        "swe": swe.get("score") if swe else None,
        "system_tps": summary["tps"],
        "tps_per_user": 1000 / tpot_p90_ms if tpot_p90_ms > 0 else None,
        "interactivity": summary["e2e_avg_interactivity"],
        "ttft_p90_ms": ((summary.get("ttft") or {}).get("percentiles") or {}).get("90.0", 0) / 1e6,
    }
    return r, metrics, debug


def fmt(v, spec):
    return format(v, spec) if v is not None else "-"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--mandatory", action="store_true", help="point carries SWE-bench accuracy")
    ap.add_argument("--summary", action="store_true", help="one line per run")
    args = ap.parse_args()

    all_ok = True
    if args.summary:
        print(f"{'run':40} {'conc':>4} {'traj':>5} {'window':>7} {'inline':>7} {'OSL':>6} "
              f"{'sys tok/s':>9} {'tok/s/user':>10} {'interact':>8} {'TTFT90':>7}  verdict")
    for run in args.runs:
        if not (run / "performance" / "result_summary.json").exists():
            print(f"{run}: no result_summary.json (run incomplete or still going)")
            all_ok = False
            continue
        report, m, debug = check_run(run, args.mandatory)
        failed_rules = {rule for ok, _, rule in report.rows if not ok}
        if debug:
            verdict = "DEBUG"
        elif not failed_rules:
            verdict = "OFFICIAL-VALID"
        elif failed_rules == {"rules §4.5.3"}:
            verdict = "VALID-4GPU"
        else:
            verdict = "INVALID"
        all_ok &= verdict == "OFFICIAL-VALID"
        if args.summary:
            print(f"{run.name:40} {m['conc']:>4} {m['trajectories']:>5} {m['window_s']:>6.0f}s "
                  f"{fmt(m['inline'], '.2%'):>7} {fmt(m['osl'], '.0f'):>6} {fmt(m['system_tps'], '.0f'):>9} "
                  f"{fmt(m['tps_per_user'], '.1f'):>10} {fmt(m['interactivity'], '.1f'):>8} {fmt(m['ttft_p90_ms'], '.0f'):>6}ms  {verdict}")
            continue
        print(f"== {run}  [{verdict}]")
        for ok, what, rule in report.rows:
            print(f"  {'PASS' if ok else 'FAIL'}  {what:60}  {rule}")
        print(f"  metrics: system_tps {m['system_tps']:.0f} tok/s, tps_per_user {fmt(m['tps_per_user'], '.1f')} "
              f"(1000/TPOT p90), interactivity {m['interactivity']:.1f} tok/s, TTFT p90 {m['ttft_p90_ms']:.0f} ms")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
