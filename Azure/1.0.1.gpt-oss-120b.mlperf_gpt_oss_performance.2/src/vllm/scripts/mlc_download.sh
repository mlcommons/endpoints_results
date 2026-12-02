# Download helpers for the official MLCommons gpt-oss-120b model and data
# (the same files and md5s that `mlcr get-ml-model-gpt-oss` /
# `get-dataset-mlperf-inference-gpt-oss` fetch with the r2-downloader).
# Sourced by quantize_fp8.sh and run_benchmark.sh; expects log() defined.

MLC_STORAGE=https://inference.mlcommons-storage.org

# r2_fetch <dataset> <path prefix in dataset> <dest dir> <include regex> [exclude regex]
# Downloads the matching files listed in <dataset>'s md5 manifest into
# <dest dir> (prefix stripped), resuming partial files, then checks their md5s.
r2_fetch() {
  local dataset=$1 prefix=$2 dest=$3 include=$4 exclude=${5:-^$} base manifest
  base=$(curl -fsSL "$MLC_STORAGE/metadata/$dataset.uri")
  manifest=$(curl -fsSL "$MLC_STORAGE/metadata/$dataset.md5" | grep -E "  $prefix" | grep -E "$include" | grep -vE "$exclude")
  mkdir -p "$dest"
  while read -r _ f; do
    local rel=${f#"$prefix"}
    mkdir -p "$dest/$(dirname "$rel")"
    log "Downloading $f"
    wget -q --show-progress -c -O "$dest/$rel" "$base/$f"
  done <<< "$manifest"
  log "Checking md5 of $(wc -l <<< "$manifest") files in $dest"
  (cd "$dest" && sed "s|  $prefix|  |" <<< "$manifest" | md5sum --quiet -c -)
}

# fetch_gptoss_model <dest dir>: openai/gpt-oss-120b (MXFP4), ~65 GB.
# Skips the original/ and metal/ copies, which nothing here uses.
fetch_gptoss_model() {
  local dest=$1 free_gb
  [[ -f "$dest/config.json" ]] && return
  mkdir -p "$dest"
  free_gb=$(df -BG --output=avail "$dest" | tail -1 | tr -dc '0-9')
  if (( free_gb < 70 )); then
    log "Only ${free_gb} GB free under $dest; the model download needs ~65 GB." >&2
    exit 1
  fi
  log "Downloading openai/gpt-oss-120b to $dest (~65 GB)"
  r2_fetch gpt-oss-model gpt-oss-120b/ "$dest" . '/(original|metal)/'
}

# fetch_gptoss_data <path in gpt-oss-data, e.g. perf/perf_eval_ref.parquet> <dest file>
fetch_gptoss_data() {
  local src=$1 dest=$2 tmp
  [[ -f "$dest" ]] && return
  log "Downloading MLPerf $src to $dest"
  tmp=$(mktemp -d)
  r2_fetch gpt-oss-data "$(dirname "$src")/" "$tmp" "  $src\$"
  mkdir -p "$(dirname "$dest")"
  mv "$tmp/$(basename "$src")" "$dest"
  rmdir "$tmp"
}
