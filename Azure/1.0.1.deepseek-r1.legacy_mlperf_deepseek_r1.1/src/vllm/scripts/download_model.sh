#!/usr/bin/env bash
# Downloads deepseek-ai/DeepSeek-R1 (the published FP8 checkpoint, ~642 GB) at the revision our results
# used, or checks a copy you already have. The model is served as published: no quantization or other
# weight transformation. Its MTP head (layer 61), used for speculative decoding, is part of the same
# checkpoint; MLPerf Endpoints v1.0 approves it by this revision (approved_drafters.yaml).
#
# Usage:
#   ./scripts/download_model.sh                              # download to $DATA_DIR/DeepSeek-R1
#   MODEL_HOST=/models/DeepSeek-R1 ./scripts/download_model.sh   # check (and repair) an existing copy
#   VERIFY_SHA256=1 ./scripts/download_model.sh              # also hash every file (~642 GB of reads)
#
# Each file is checked against the Hugging Face file list of that revision (size, and sha256 with
# VERIFY_SHA256=1). Missing files are downloaded (resumable); files that differ are downloaded again and
# replace the copy's. A copy that passes is recorded in $DATA_DIR/model_verified.txt (a complete copy is not
# written to, so it can be read-only); run_benchmark.sh requires that record. MODEL_HOST may be a folder of
# symlinks (e.g. to files on a share); run_benchmark.sh mounts their targets, and a file downloaded again
# replaces its link, not the shared file.
set -euo pipefail

SETUPS=$(cd "$(dirname "$0")/.." && pwd)
DATA_DIR=${DATA_DIR:-$SETUPS/data}
MODEL_HOST=${MODEL_HOST:-$DATA_DIR/DeepSeek-R1}
REPO=deepseek-ai/DeepSeek-R1
REVISION=56d4cbbb4d29f4355bab4b9a39ccb717a14ad5ad   # MLPerf Endpoints v1.0 approved_drafters.yaml: git-sha1 of this revision
VERIFY_SHA256=${VERIFY_SHA256:-0}

log() { echo "[$(date +%H:%M:%S)] $*"; }
command -v uvx > /dev/null || { echo "uvx not found: install uv (https://docs.astral.sh/uv/)" >&2; exit 1; }

# File list (path, size, sha256 of LFS files) of the pinned revision.
LIST=$(mktemp)
trap 'rm -f "$LIST"' EXIT
curl -fsSL "https://huggingface.co/api/models/$REPO/tree/$REVISION?recursive=1" | python3 -c '
import json, sys
for f in json.load(sys.stdin):
    if f["type"] == "file":
        print(f["path"], f["size"], (f.get("lfs") or {}).get("oid", "-"))' > "$LIST"
n_files=$(wc -l < "$LIST")
total_gb=$(awk '{ s += $2 } END { printf "%d", s / 1e9 }' "$LIST")
log "$REPO@${REVISION:0:8}: $n_files files, $total_gb GB"

# Downloads the given files of the revision. $1 = 1 replaces files that exist: without --force-download, hf
# keeps a file that its local-dir metadata (.cache/huggingface) lists as downloaded at this revision, even
# if the file has changed since.
fetch() {
  local force=$1; shift
  (( $# )) || return 0
  local need_gb free_gb opts=() note=" (resumable; rerun if interrupted)"
  if (( force )); then opts=(--force-download); note=" (replacing files that differ)"; fi
  need_gb=$(printf '%s\n' "$@" | awk 'NR == FNR { want[$1] = 1; next } ($1 in want) { s += $2 } END { printf "%d", s / 1e9 + 1 }' - "$LIST")
  free_gb=$(df -BG --output=avail "$MODEL_HOST" | tail -1 | tr -dc '0-9')
  if (( free_gb < need_gb + 10 )); then
    echo "Only $free_gb GB free under $MODEL_HOST; $need_gb GB still to download." >&2
    exit 1
  fi
  log "Downloading $# file(s), $need_gb GB, to $MODEL_HOST$note"
  uvx --from 'huggingface_hub[hf_xet]>=0.34' hf download "$REPO" --revision "$REVISION" --local-dir "$MODEL_HOST" \
    "${opts[@]}" "$@"
}
# Prints the files of list $1 (path size sha256) that are missing or differ (size, and sha256 with VERIFY_SHA256=1).
check() {
  local path size sha f
  while read -r path size sha; do
    f=$MODEL_HOST/$path
    if [[ ! -f "$f" || $(stat -L -c %s "$f") != "$size" ]]; then
      echo "$path"
    elif [[ "$VERIFY_SHA256" == 1 && "$sha" != - && $(sha256sum "$f" | cut -d' ' -f1) != "$sha" ]]; then
      echo "$path"
    fi
  done < "$1"
}

mkdir -p "$MODEL_HOST"
missing=(); differ=()
while read -r path size _; do
  if [[ ! -e "$MODEL_HOST/$path" ]]; then missing+=("$path")
  elif [[ $(stat -L -c %s "$MODEL_HOST/$path") != "$size" ]]; then differ+=("$path"); fi
done < "$LIST"
fetch 0 "${missing[@]}"
fetch 1 "${differ[@]}"

log "Checking $n_files files$([[ "$VERIFY_SHA256" == 1 ]] && echo ' (size and sha256)' || echo ' (size)')"
mapfile -t bad < <(check "$LIST")
if (( ${#bad[@]} )); then   # e.g. same size but a different sha256: download those again, once
  printf '  differs: %s\n' "${bad[@]}" >&2
  fetch 1 "${bad[@]}"
  mapfile -t bad < <(check <(printf '%s\n' "${bad[@]}" | awk 'NR == FNR { want[$1] = 1; next } ($1 in want)' - "$LIST"))
fi
if (( ${#bad[@]} )); then
  printf '  wrong or missing: %s\n' "${bad[@]}" >&2
  echo "The copy at $MODEL_HOST does not match $REPO@$REVISION, even after downloading these files again." >&2
  exit 1
fi
mkdir -p "$DATA_DIR"
record="$(realpath "$MODEL_HOST") $REPO $REVISION"
grep -qxF "$record" "$DATA_DIR/model_verified.txt" 2>/dev/null || echo "$record" >> "$DATA_DIR/model_verified.txt"
log "VERIFY OK: $MODEL_HOST is $REPO@$REVISION (recorded in $DATA_DIR/model_verified.txt)"
