"""Locations every library agrees on: the repository, its engines/ folder and the vLLM source of the serving image.

Site- and vendor-specific values (data folder, images, profilers) are in common.platforms; experiment folders and
their names are in common.layout.
"""
from __future__ import annotations

import os
import re

# src/ of the checkout: the folder holding the libraries (common.testing.PACKAGES)
SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_checkout = os.path.dirname(SRC_DIR)
# The repository: $GENTIC_REPO_ROOT, else the checkout this package runs from, else the current directory
REPO_ROOT = os.environ.get("GENTIC_REPO_ROOT") or (
    _checkout if os.path.isdir(os.path.join(_checkout, "src", "benchmarking", "configs")) else os.getcwd())
# Small results of every experiment (summaries, reports, configs): in the repository, not committed
ENGINES_DIR = os.path.join(REPO_ROOT, "engines", "krai_gentic")
BENCH_CONFIGS = os.path.join(SRC_DIR, "benchmarking", "configs")



def dockerfile_commit(path):
    """The vLLM commit a Dockerfile builds (ARG VLLM_COMMIT), or None."""
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            m = re.search(r"^ARG VLLM_COMMIT=([0-9a-f]{40})", f.read(), re.M)
        if m:
            return m.group(1)
    return None


def default_vllm_src():
    """$GENTIC_VLLM_SRC, else the folder the serving image is built from ($GENTIC_IMAGE_SRC, --image-src), else
    ../vllm next to the repository."""
    return (os.environ.get("GENTIC_VLLM_SRC") or os.environ.get("GENTIC_IMAGE_SRC")
            or os.path.join(os.path.dirname(REPO_ROOT), "vllm"))
