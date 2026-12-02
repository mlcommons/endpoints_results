#!/usr/bin/env bash
# Freeze the KEPT patch stack (patches/MANIFEST, in order) into an image built FROM the pinned digest.
# Submission runs must use this image instead of bind-mount overlays (patches/README.md step 5).
#   scripts/build_frozen_image.sh [tag]     -> prints the image tag; records digest + patch list in docker/frozen.lock
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
BASE_DIGEST="vllm/vllm-openai-rocm@sha256:e7d4d8643501172acc5e9a6fcc3739680359613c2904ec977cde9e721e798e82"
IDS=$("$REPO/scripts/apply_patches.sh" ids | paste -sd, -)
[ -n "$IDS" ] || { echo "MANIFEST is empty; nothing to freeze" >&2; exit 1; }
STAMP=$(date -u +%Y%m%d)
HASH=$(cd "$REPO" && find $(scripts/apply_patches.sh mounts | cut -d: -f1) -type f | sort | xargs sha256sum | sha256sum | cut -c1-12)
TAG="${1:-krai/vllm-openai-rocm-dsv41:frozen-${STAMP}-${HASH}}"
CTX=$(mktemp -d); trap 'rm -rf "$CTX"' EXIT
mkdir -p "$CTX/overlay"
# materialise the effective overlay (later MANIFEST entry wins, same rule as apply_patches.sh)
while IFS= read -r line; do
  src="${line%%:*}"; rest="${line#*:}"; dst="${rest%%:*}"
  mkdir -p "$CTX/overlay/$(dirname "$dst")"; cp "$src" "$CTX/overlay/$dst"
done < <("$REPO/scripts/apply_patches.sh" mounts)
cp -r "$REPO/patches" "$CTX/patches_src"; rm -rf "$CTX"/patches_src/*/orig
cat > "$CTX/Dockerfile" <<DF
# Frozen KEPT kernel-patch stack for the KRAI MLPerf Endpoints submission (DeepSeek-V4.1-Flash, 8x MI300X).
# Base: the pinned vLLM ROCm nightly, by digest. Patches: ${IDS} (see /opt/krai/patches for META + diffs).
FROM ${BASE_DIGEST}
COPY overlay/ /
COPY patches_src/ /opt/krai/patches/
LABEL org.krai.mlperf.base_digest="${BASE_DIGEST}" org.krai.mlperf.patches="${IDS}" org.krai.mlperf.overlay_sha="${HASH}"
DF
docker build -q -t "$TAG" "$CTX" >/dev/null
printf 'tag: %s\nbase_digest: %s\npatches: %s\noverlay_sha: %s\nbuilt: %s\n' "$TAG" "$BASE_DIGEST" "$IDS" "$HASH" "$(date -u +%FT%TZ)" > "$REPO/docker/frozen.lock"
echo "$TAG"
