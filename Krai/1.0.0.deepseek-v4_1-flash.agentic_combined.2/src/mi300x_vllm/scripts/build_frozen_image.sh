#!/usr/bin/env bash
# Freeze a patch stack into an image built FROM the pinned digest.
# Submission runs must use this image instead of bind-mount overlays (patches/README.md step 5).
#   scripts/build_frozen_image.sh [tag]     -> prints the image tag; records digest + patch list in docker/frozen.lock
#   env: PATCHES=<id>,<id>,...  the exact stack, in order (default: the working patches/MANIFEST)
#        RELEASE=r2.0           recorded in the lock and the image labels
# The previous lock is kept as docker/locks/<its tag suffix>.lock, so every release's image stays traceable.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
BASE_DIGEST="vllm/vllm-openai-rocm@sha256:e7d4d8643501172acc5e9a6fcc3739680359613c2904ec977cde9e721e798e82"
if [ -n "${PATCHES:-}" ]; then
  read -r -a SEL <<< "$(echo "$PATCHES" | tr ',' ' ')"
  resolve() { SKIP_MANIFEST=1 "$REPO/scripts/apply_patches.sh" "$1" "${SEL[@]}"; }
else
  resolve() { "$REPO/scripts/apply_patches.sh" "$1"; }
fi
IDS=$(resolve ids | paste -sd, -)
[ -n "$IDS" ] || { echo "no patches selected; nothing to freeze" >&2; exit 1; }
# a file shipped by two patches: the later must be a superset of the earlier (002 -> 007 -> 005 are built that way);
# apply_patches.sh prints each such file to stderr
STAMP=$(date -u +%Y%m%d)
HASH=$(cd "$REPO" && resolve mounts | cut -d: -f1 | sort | xargs sha256sum | sha256sum | cut -c1-12)
TAG="${1:-krai/vllm-openai-rocm-dsv41:frozen-${STAMP}-${HASH}}"
CTX=$(mktemp -d); trap 'rm -rf "$CTX"' EXIT
mkdir -p "$CTX/overlay" "$CTX/patches_src"
# materialise the effective overlay (later entry wins, same rule as apply_patches.sh)
while IFS= read -r line; do
  src="${line%%:*}"; rest="${line#*:}"; dst="${rest%%:*}"
  mkdir -p "$CTX/overlay/$(dirname "$dst")"; cp "$src" "$CTX/overlay/$dst"
done < <(resolve mounts)
# ship only the frozen patches' records (META, diff, tests), not the whole working patches/ dir
for id in ${IDS//,/ }; do cp -r "$REPO/patches/$id" "$CTX/patches_src/"; done
rm -rf "$CTX"/patches_src/*/orig; find "$CTX/patches_src" \( -name __pycache__ -o -name '*.pyc' \) -prune -exec rm -rf {} +
cat > "$CTX/Dockerfile" <<DF
# Frozen patch stack for the KRAI MLPerf Endpoints submission (DeepSeek-V4.1-Flash, 8x MI300X)${RELEASE:+, release ${RELEASE}}.
# Base: the pinned vLLM ROCm nightly, by digest. Patches: ${IDS} (see /opt/krai/patches for META + diffs).
FROM ${BASE_DIGEST}
COPY overlay/ /
COPY patches_src/ /opt/krai/patches/
LABEL org.krai.mlperf.base_digest="${BASE_DIGEST}" org.krai.mlperf.patches="${IDS}" org.krai.mlperf.overlay_sha="${HASH}" org.krai.mlperf.release="${RELEASE:-}"
DF
docker build -q -t "$TAG" "$CTX" >/dev/null
if [ -f "$REPO/docker/frozen.lock" ]; then
  OLD=$(awk '/^tag:/{print $2}' "$REPO/docker/frozen.lock")
  [ "$OLD" = "$TAG" ] || { mkdir -p "$REPO/docker/locks"; cp "$REPO/docker/frozen.lock" "$REPO/docker/locks/${OLD##*:}.lock"; }
fi
{ printf 'tag: %s\nbase_digest: %s\npatches: %s\noverlay_sha: %s\nbuilt: %s\n' "$TAG" "$BASE_DIGEST" "$IDS" "$HASH" "$(date -u +%FT%TZ)"
  printf 'image_id: %s\n' "$(docker image inspect -f '{{.Id}}' "$TAG")"
  [ -n "${RELEASE:-}" ] && printf 'release: %s\n' "$RELEASE"; } > "$REPO/docker/frozen.lock"
echo "$TAG"
