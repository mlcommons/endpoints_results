# Frozen KEPT kernel-patch stack for the KRAI MLPerf Endpoints submission (DeepSeek-V4.1-Flash, 8x MI300X).
# Base: the pinned vLLM ROCm nightly, by digest. Patches: 002-moe-a16w4-gfx942-gluon-dequant,004-vllm-a16w4-pad128,007-moe-a16w4-gfx942-decode-cfg,005-moe-a16w4-gfx942-valu-shave (see /opt/krai/patches for META + diffs).
# Build: docker build -t krai/vllm-openai-rocm-dsv41:frozen -f docker/Dockerfile .   (context = this directory's parent)
FROM vllm/vllm-openai-rocm@sha256:e7d4d8643501172acc5e9a6fcc3739680359613c2904ec977cde9e721e798e82
COPY docker/overlay/ /
COPY patches/ /opt/krai/patches/
LABEL org.krai.mlperf.base_digest="vllm/vllm-openai-rocm@sha256:e7d4d8643501172acc5e9a6fcc3739680359613c2904ec977cde9e721e798e82" org.krai.mlperf.patches="002-moe-a16w4-gfx942-gluon-dequant,004-vllm-a16w4-pad128,007-moe-a16w4-gfx942-decode-cfg,005-moe-a16w4-gfx942-valu-shave" org.krai.mlperf.overlay_sha="c1fd5fa09d8f"
