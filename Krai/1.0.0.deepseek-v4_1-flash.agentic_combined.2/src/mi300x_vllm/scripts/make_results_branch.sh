#!/usr/bin/env bash
# Commit a READY submission tree to a new branch of the KRAI results repo (krai/endpoints_results_v1.0_Krai), H200 layout.
# Rule book RB-9: branch from origin/main, one commit, events.jsonl kept out (it goes to PRISM), never pushed by this script.
#
#   scripts/make_results_branch.sh <submission_root> [branch]   (branch default: mi300x_n8.dsv41f.<YYYYMMDD of today>)
#   env: RESULTS_REPO (default /home/hasith/endpoints_results_v1.0_Krai)
set -euo pipefail
ROOT="${1:?submission root, e.g. /mnt/llm_data/krai/mlperf/submission_r2.0}"; BR="${2:-mi300x_n8.dsv41f.$(date -u +%Y%m%d)}"
REPO_DIR="${RESULTS_REPO:-/home/hasith/endpoints_results_v1.0_Krai}"; HERE="$(cd "$(dirname "$0")/.." && pwd)"
python3 "$HERE/scripts/verify_submission.py" "$ROOT/runs" > "$ROOT/verify_report.txt" 2>&1 || { grep '^FAIL' "$ROOT/verify_report.txt" >&2; echo "tree is NOT READY; no branch made" >&2; exit 1; }
VER=$(awk 'NR==1{print $1}' "$ROOT/RELEASE")
cd "$REPO_DIR"
[ -z "$(git status --porcelain)" ] || { echo "$REPO_DIR has uncommitted changes; clean it first" >&2; exit 1; }
git fetch -q origin
git rev-parse -q --verify "refs/heads/$BR" >/dev/null && { echo "branch $BR exists locally; pick another name or delete it" >&2; exit 1; }
git ls-remote --exit-code --heads origin "$BR" >/dev/null 2>&1 && { echo "branch $BR exists on origin; pick another name" >&2; exit 1; }
git checkout -q --no-track -b "$BR" origin/main   # --no-track: a plain "git push" must never target main
rsync -a --exclude='events.jsonl' --exclude='__pycache__/' --exclude='*.pyc' "$ROOT/runs/" runs/
rsync -a --delete --exclude='__pycache__/' --exclude='*.pyc' "$ROOT/shared/" shared/
cp "$ROOT/RELEASE" "$ROOT/verify_report.txt" .
git add -A
N=$(git diff --cached --name-only | wc -l); BIG=$(git diff --cached --name-only | xargs -r -I{} stat -c '%s {}' {} 2>/dev/null | sort -n | tail -1)
POINTS=$(ls runs | sed 's/deepseek-v4_1-flash_//' | sort -V | tr '\n' ' ')
git -c user.name="$(git config user.name || echo 'Hasith (KRAI)')" -c user.email="$(git config user.email || echo hasith@krai.ai)" commit -q -F - <<EOF
MI300X DeepSeek-V4.1-Flash agentic submission ($VER): 8x MI300X

Points: $POINTS
$(sed -n '1,3p' "$ROOT/RELEASE")
verify_report.txt: $(tail -1 verify_report.txt), $(grep -c '^PASS' verify_report.txt) checks. events.jsonl kept out of git (.gitignore);
it is uploaded with the PRISM runs.
EOF
echo "committed $(git rev-parse --short HEAD) on $BR in $REPO_DIR ($N files; largest: $BIG)"
echo "not pushed. To publish (explicit refspec, never main): git -C $REPO_DIR push -u origin $BR:refs/heads/$BR"
