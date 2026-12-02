# A stock serving image with Python-only vLLM patches applied on top: the DSv4.1F Endpoints submission's
# optimised arm (stock arm = the base image itself).
#
# Base: vllm_server.dockerfile built with VLLM_BASE_TAG=v0.32.0 and VLLM_COMMIT=<v0.32.0's commit>, i.e. the
# official vllm/vllm-openai:v0.32.0 plus the Nsight Systems CLI and the vLLM source at /vllm-workspace/vllm.
# Patches: every PATCH_DIR/*.patch, in name order, applied to the installed vllm package and to the source copy.
#
# Nothing is compiled: the compiled kernels (.so) stay the base image's, which is right only for patches that
# change Python files (Triton kernels are JIT-compiled at run time). Each patch is applied with git to the source
# copy, then the changed files are copied into the installed package. The build fails if a patch touches anything
# other than vllm/**/*.py, if it does not apply, or if an installed file it changes differs from the source's.
# build_v032_images.sh builds both images and records their ids and the patches' checksums.
ARG BASE_IMAGE=wongcannan/vllm-v0.32.0-nsys-withsrc:v1.0
FROM ${BASE_IMAGE}
ARG PATCH_DIR=patches/v0.32.0
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
COPY ${PATCH_DIR}/ /patches/
RUN set -e; \
    site=$(python3 -c 'import sysconfig; print(sysconfig.get_path("platlib"))'); \
    for p in /patches/*.patch; do \
        files=$(sed -n 's|^+++ b/||p' "$p"); \
        if grep -qv '^vllm/.*\.py$' <<< "$files"; then echo "$p changes non-Python files: $files" >&2; exit 1; fi; \
        for f in $files; do \
            cmp "$site/$f" "/vllm-workspace/vllm/$f" \
                || { echo "$f: the installed file is not the source's, so the patch would not apply to it" >&2; exit 1; }; \
        done; \
        git -C /vllm-workspace/vllm apply "$p"; \
        for f in $files; do cp "/vllm-workspace/vllm/$f" "$site/$f"; python3 -m py_compile "$site/$f"; done; \
        echo "applied $(basename "$p"): $files"; \
    done; \
    sha256sum /patches/*.patch > /patches/SHA256SUMS; \
    python3 -c "import vllm; print('vllm', vllm.__version__)"
LABEL gentic.vllm.patches="0001-dsa-candidate-blocks-s1 0002-dspark-budget-leak-59468"
