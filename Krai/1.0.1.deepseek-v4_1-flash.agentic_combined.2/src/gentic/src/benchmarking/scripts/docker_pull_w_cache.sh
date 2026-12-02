#!/usr/bin/env bash
set -e

# ! For versions like :latest, manually refresh once a more updated version is pushed to the registry

HPE_DATA_DIR='/hpelustre/krai/krai_gentic'
IMAGE_REF=$1
# Default cache: <data folder>/docker_cache; GENTIC_DATA_DIR overrides the data folder (unset = HPE one)
DATA_DIR=${GENTIC_DATA_DIR:-$HPE_DATA_DIR}
CACHE_DIR=${2:-$DATA_DIR/docker_cache}
CHMOD_IMAGE='ubuntu:24.04'

mkdir -p "$CACHE_DIR"

IMAGE_KEY=$(printf '%s' "$IMAGE_REF" | tr '/:@' '___')
ARCHIVE_PATH="${CACHE_DIR}/${IMAGE_KEY}.tar"

# The root-owned-archive fixup is only needed on the HPE Lustre data folder;
# any other cache location is left alone
RESOLVED_CACHE_DIR=$(realpath -m "$CACHE_DIR")
RESOLVED_HPE_DATA_DIR=$(realpath -m "$HPE_DATA_DIR")
case "$RESOLVED_CACHE_DIR/" in
    "$RESOLVED_HPE_DATA_DIR"/*) ON_HPE_DATA_DIR=1 ;;
    *) ON_HPE_DATA_DIR=0 ;;
esac

chmod_archive()
{
    if [ "$ON_HPE_DATA_DIR" != 1 ]; then
        return 0
    fi
    docker run --rm \
        --entrypoint bash \
        --env ARCHIVE_PATH="$ARCHIVE_PATH" \
        --volume "$CACHE_DIR:$CACHE_DIR" \
        "$CHMOD_IMAGE" \
        -c 'chmod 0660 "$ARCHIVE_PATH"'
}

# Save via a temp file so concurrent callers never see a partial archive
save_archive()
{
    echo "Saving image to $ARCHIVE_PATH"
    # Explicit returns: set -e is ignored when this runs on the left of ||
    TMP_PATH=$(mktemp "$ARCHIVE_PATH.tmp.XXXXXX") || return 1
    trap 'rm -f "$TMP_PATH"' EXIT
    docker image save --output "$TMP_PATH" "$IMAGE_REF" || return 1
    mv "$TMP_PATH" "$ARCHIVE_PATH" || return 1
    chmod_archive
}

if docker image inspect "$IMAGE_REF" > /dev/null 2>&1; then
    echo "Image already present locally, skipping load"
    if [ ! -f "$ARCHIVE_PATH" ]; then
        # Populate the shared cache, but don't fail the run if that doesn't work
        ( save_archive ) || echo "Warning: failed to save $IMAGE_REF to cache" >&2
    fi
    exit 0
fi

if [ -f "$ARCHIVE_PATH" ]; then
    if [ ! -r "$ARCHIVE_PATH" ]; then
        chmod_archive
    fi
    echo "Found local cache, loading..."
    docker image load --input "$ARCHIVE_PATH"
else
    echo "Unable to locate local cached image, pulling..."
    docker pull "$IMAGE_REF"
    save_archive
fi