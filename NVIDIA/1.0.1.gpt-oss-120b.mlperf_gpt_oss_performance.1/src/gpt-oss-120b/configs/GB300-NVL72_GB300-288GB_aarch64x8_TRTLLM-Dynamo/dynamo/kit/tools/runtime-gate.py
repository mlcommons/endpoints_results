#!/usr/bin/env python3
"""Fail before loading weights if the Dynamo overlay shadows or changes an engine package.

DYNAMO_OVERLAY is the prepared overlay directory (python/ and overlay-receipt.json); DYNAMO_VERSION the expected Dynamo
version (default 1.4.2)."""
import importlib.metadata as md
import json
import os
from pathlib import Path

root = Path(os.environ['DYNAMO_OVERLAY'])
version_expected = os.environ.get('DYNAMO_VERSION', '1.4.2')
receipt = json.loads((root / 'overlay-receipt.json').read_text())
# The receipt lists the engine packages the overlay must leave alone as `protected_distributions` or, in overlays
# prepared by an older script, `base_engine_versions`.
protected = receipt.get('protected_distributions') or receipt.get('base_engine_versions')
assert protected, 'overlay-receipt.json names no protected engine packages (protected_distributions / base_engine_versions)'
for name, version in protected.items():
    dist = md.distribution(name)
    assert dist.version == version, (name, dist.version, version)
    assert not str(dist.locate_file('')).startswith(str(root / 'python')), name
for name in ['ai-dynamo', 'ai-dynamo-runtime']:
    assert md.version(name) == version_expected, (name, md.version(name), version_expected)
# Rust core only: importing dynamo.trtllm pulls in tensorrt_llm, which initializes MPI; on a
# DEP8 rank 0 alone, MPI_Finalize then waits forever for the other ranks.
import dynamo._core  # noqa: E402,F401

controls = [k for k in sorted(os.environ) if k.startswith(('TLLM_GPT_OSS_', 'TRTLLM_', 'UCX_'))]
print('RUNTIME_GATE_PASSED', json.dumps({
    'tensorrt-llm': md.version('tensorrt-llm'), 'ai-dynamo': md.version('ai-dynamo'),
    'image_sha256': receipt['base_image_sha256'],
    'env': {k: os.environ[k] for k in controls},
    'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES')}, sort_keys=True), flush=True)
