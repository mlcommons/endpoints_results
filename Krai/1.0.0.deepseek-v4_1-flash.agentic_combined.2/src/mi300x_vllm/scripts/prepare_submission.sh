#!/usr/bin/env bash
# Build a versioned, verified submission tree from full-run directories. Applies every rule-book item (RB-1..RB-8,
# docs/submission_rulebook.md) by construction and refuses to finish unless scripts/verify_submission.py says READY.
#
#   scripts/prepare_submission.sh <version> <target_cohort> <run_dir> [<run_dir> ...]
#   e.g. scripts/prepare_submission.sh r2.0 2026-12-C0 /mnt/llm_data/krai/mlperf/runs/fast_full-c{32,40,64,128,256,384}_C* \
#            /mnt/llm_data/krai/mlperf/runs/fast_full-c512-tp2x4-haproxy_C512
#   env: NOTE="one line for RELEASE"   ROOT=<tree> (default /mnt/llm_data/krai/mlperf/submission_<version>)   FORCE=1 (replace ROOT)
#
# It never pushes and never touches PRISM: the results branch is scripts/make_results_branch.sh, PRISM is /submit.
set -euo pipefail
VER="${1:?version, e.g. r2.0}"; COHORT="${2:?target cohort, e.g. 2026-12-C0}"; shift 2
[ $# -ge 1 ] || { echo "usage: $0 <version> <cohort> <run_dir>..." >&2; exit 2; }
[[ "$VER" =~ ^r[0-9]+\.[0-9]+$ ]] || { echo "version must look like r2.0" >&2; exit 2; }
[[ "$COHORT" =~ ^[0-9]{4}-[0-9]{2}-C[01]$ ]] || { echo "cohort must look like 2026-12-C0" >&2; exit 2; }
REPO="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="${ROOT:-/mnt/llm_data/krai/mlperf/submission_${VER}}"
if [ -e "$ROOT" ]; then
  [ "${FORCE:-0}" = 1 ] || { echo "$ROOT exists; a released tree is never overwritten (FORCE=1 to rebuild an unreleased one)" >&2; exit 1; }
  rm -rf "${ROOT:?}"
fi

# --- pre-flight: one run dir per concurrency, each a full run, all on the image the frozen lock names
declare -A SEEN; CS=()
LOCK_TAG=$(awk '/^tag:/{print $2}' "$REPO/docker/frozen.lock")
for RUN in "$@"; do
  BC="$RUN/server_configs/bench_config_resolved.yaml"
  [ -f "$BC" ] && [ -f "$RUN/report.txt" ] && [ -f "$RUN/server_configs/server_cmd.txt" ] || { echo "not a finished full run: $RUN" >&2; exit 1; }
  C=$(grep -m1 -oE "target_concurrency: *[0-9]+" "$BC" | grep -oE "[0-9]+$")
  T=$(grep -m1 -oE "num_trajectories_to_issue: *[0-9]+" "$BC" | grep -oE "[0-9]+$")
  [ $(( T % 613 )) = 0 ] || { echo "C$C: $T trajectories is a fast-loop run, not a full run ($RUN)" >&2; exit 1; }
  [ -z "${SEEN[$C]:-}" ] || { echo "C$C given twice: ${SEEN[$C]} and $RUN" >&2; exit 1; }
  IMG=$(awk '/^image:/{print $2}' "$RUN/server_configs/provenance.txt")
  [ "$IMG" = "$LOCK_TAG" ] || { echo "C$C ran $IMG, not the frozen image $LOCK_TAG (RB-5)" >&2; exit 1; }
  grep -q "^Total samples failed: 0$" "$RUN/report.txt" || { echo "C$C has failed samples; rerun the point (RB-3)" >&2; exit 1; }
  SEEN[$C]="$RUN"; CS+=("$C")
done
CMAX=$(printf '%s\n' "${CS[@]}" | sort -n | tail -1)
for t in templates/system_desc.json templates/point.yaml.template; do   # RB-7: declared range = highest submitted point
  grep -qE "max_supported_concurrency\"?: *$CMAX\b" "$REPO/$t" || { echo "$t: max_supported_concurrency must be $CMAX (the highest point); update the template first" >&2; exit 1; }
done

# --- build: each point (RB-1 resolved config, RB-2 per-point system_desc, RB-4 router log), then shared (RB-6), then RELEASE (RB-8)
mkdir -p "$ROOT/runs"
CMIN=$(( $(printf '%s\n' "${CS[@]}" | sort -n | head -1) < 32 ? $(printf '%s\n' "${CS[@]}" | sort -n | head -1) : 32 ))   # RB-16: C_min as the official checker derives it
for C in $(printf '%s\n' "${CS[@]}" | sort -n); do C_MIN=$CMIN bash "$REPO/scripts/finalize_point.sh" "${SEEN[$C]}" "$ROOT" "$COHORT"; done
bash "$REPO/scripts/make_shared.sh" "$ROOT"
{ echo "$VER  $(date -u +%F)  points: $(printf 'C%s ' $(printf '%s\n' "${CS[@]}" | sort -n))cohort $COHORT  image $LOCK_TAG"
  [ -n "${NOTE:-}" ] && echo "$NOTE"
  for C in $(printf '%s\n' "${CS[@]}" | sort -n); do echo "  C$C <- run $(basename "${SEEN[$C]}")"; done   # names only: RB-14 forbids local paths
  echo "Every number in this tree comes from the run folders above; verify_report.txt is the rule check of this exact tree."; } > "$ROOT/RELEASE"

# --- verify: the tree is only usable if every rule passes
if VERIFY_DEEP=1 python3 "$REPO/scripts/verify_submission.py" "$ROOT/runs" > "$ROOT/verify_report.txt" 2>&1; then
  echo "$VER: READY ($(grep -c '^PASS' "$ROOT/verify_report.txt") checks, $(grep -c '^WARN' "$ROOT/verify_report.txt") warnings) -> $ROOT"
else
  grep '^FAIL' "$ROOT/verify_report.txt" >&2; echo "$VER: NOT READY, see $ROOT/verify_report.txt" >&2; exit 1
fi

# --- RB-16: the OFFICIAL MLCommons checker on the exact bundle PRISM would build (offline, no token): 0 errors required.
# Warnings must be on the accepted list (docs/submission_rulebook.md, "Accepted official-checker warnings") or ALLOW_WARNINGS=1.
CLI_DIR="${CLI_DIR:-/home/hasith/mlperf_guidelines/endpoints-submission-cli}"
if [ -d "$CLI_DIR" ]; then
  OC="$ROOT/.official_check"; rm -rf "${OC:?}"
  uv run --project "$CLI_DIR" python "$REPO/scripts/official_check.py" "$ROOT" --keep "$OC" --json "$ROOT/official_check.json" > "$ROOT/official_check_report.txt" 2>&1 || true
  python3 - "$ROOT/official_check.json" "${ALLOW_WARNINGS:-0}" <<'PY' || exit 1
import json, sys
r = json.load(open(sys.argv[1])); items = r if isinstance(r, list) else r.get("results", [])
ACCEPTED = ("no steady_state block",)   # reference client default (steady_state.enabled false); same on the H200 reference
err = [x for x in items if str(x.get("severity")).lower() == "error"]
wrn = [x for x in items if str(x.get("severity")).lower() == "warning"]
new = [x for x in wrn if not any(a in str(x.get("message", "")) for a in ACCEPTED)]
print(f"official checker: {len(items)} results, {len(err)} errors, {len(wrn)} warnings ({len(wrn) - len(new)} accepted)")
for x in err + new: print(f"  {x.get('severity')}: {str(x.get('message'))[:200]}")
sys.exit(1 if err or (new and sys.argv[2] != "1") else 0)
PY
  rm -rf "${OC:?}"
else
  echo "WARNING: $CLI_DIR not found; the official checker was not run (RB-16). Run it before /submit." >&2
fi
echo "next: add a $VER section to docs/results_record.md, then scripts/make_results_branch.sh $ROOT"
