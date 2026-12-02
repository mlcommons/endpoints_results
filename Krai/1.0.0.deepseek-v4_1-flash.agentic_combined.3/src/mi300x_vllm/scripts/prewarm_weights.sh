#!/usr/bin/env bash
# Pull the model shards into the OS page cache before launching vLLM.
# Cold/contended loads took 1,969 s on 2026-10-20; warm loads take ~106 s.
# Usage: scripts/prewarm_weights.sh [model_dir]
set -euo pipefail
MODEL_DIR="${1:-/mnt/llm_data/krai/models/DeepSeek-V4.1-Flash}"
start=$(date +%s)
read -r cached total < <(fincore --bytes --noheadings "$MODEL_DIR"/*.safetensors | awk '{r+=$1; s+=$3} END {print r, s}')
printf '[prewarm] page cache: %.0f / %.0f GiB (%.0f%%)\n' "$(echo "$cached/2^30" | bc -l)" "$(echo "$total/2^30" | bc -l)" "$(echo "100*$cached/$total" | bc -l)"
if [ "$cached" -ge "$total" ]; then echo "[prewarm] already warm"; exit 0; fi
echo "[prewarm] reading uncached shards (8 parallel) ..."
fincore --bytes --noheadings "$MODEL_DIR"/*.safetensors | awk '$1 < $3 {print $4}' \
  | xargs -P 8 -I{} sh -c 'cat "{}" > /dev/null'
echo "[prewarm] done in $(( $(date +%s) - start )) s"
