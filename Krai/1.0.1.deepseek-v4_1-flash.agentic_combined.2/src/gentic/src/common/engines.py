"""Inference engines: what differs between vLLM and SGLang when a run serves a model, in one place.

    from common.engines import engine
    e = engine(server_config)                  # --engine / $GENTIC_ENGINE, else launch.engine, else vllm
    e.serve_args(model, port)                  # ["sglang", "serve", "--model-path", model, ...]
    e.gpus(flags)                              # GPUs one server uses

Server configs keep one flag block, `vllm_config` (env, fixed_params, var_params), in the flags of the config's
engine (launch.engine). A vLLM config also runs on another engine: `translate` maps the vLLM flags that have an
equivalent (tensor-parallel-size -> tp-size, max-num-seqs -> max-running-requests, ...) and refuses the others, so
one config serves both engines while it uses only common flags. Pins (common.platforms) name each engine's images.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from .layout import flag_name

DEFAULT = "vllm"


def _same(name):
    return lambda value, flags: {name: value}


def _expert_parallel(value, flags):
    """vLLM's --enable-expert-parallel spreads experts over all the server's GPUs; SGLang names that size."""
    if value in (False, None):
        return {}
    return {"ep-size": int(flags.get("tensor-parallel-size", 1)) * int(flags.get("data-parallel-size", 1))}


def _dp_attention(flags):
    """vLLM's DP with expert parallelism is one MoE over all GPUs with attention per DP rank: SGLang's DP attention."""
    return int(flags.get("data-parallel-size", 1)) > 1 and flags.get("enable-expert-parallel") not in (False, None)


def _sglang_tp(value, flags):
    """With DP attention SGLang's tp-size covers every GPU; otherwise DP ranks are replicas of tp-size GPUs."""
    return {"tp-size": int(value) * (int(flags["data-parallel-size"]) if _dp_attention(flags) else 1)}


def _sglang_dp(value, flags):
    dp = int(value)
    if dp == 1:
        return {}
    out = {"dp-size": dp}
    if _dp_attention(flags):
        out["enable-dp-attention"] = True
        if "tensor-parallel-size" not in flags:
            out["tp-size"] = dp
    return out


def parameter_args(parameters):
    """A server's command-line flags from a config's {flag: value}: true is the bare flag, false leaves it out, a dict
    or list is compact JSON."""
    args = []
    for name, value in parameters.items():
        flag = f"--{flag_name(name)}"
        if value is True:
            args.append(flag)
        elif value is False:
            continue
        elif isinstance(value, (dict, list)):
            args.extend([flag, json.dumps(value, separators=(",", ":"))])
        else:
            args.extend([flag, str(value)])
    return args


# Python that prints the server flags an engine's image accepts, one per line, without dashes (Engine.server_flags)
LIST_FLAGS = {
    # make_arg_parser moved: entrypoints.common (vLLM main since about 2026-10, the nightly 6e780d14), entrypoints.launchers
    # (v0.30.0), entrypoints.openai (older)
    "vllm": "try:\n    from vllm.entrypoints.common.cli_args import make_arg_parser\n"
            "except ImportError:\n    try:\n        from vllm.entrypoints.launchers.cli_args import make_arg_parser\n"
            "    except ImportError:\n        from vllm.entrypoints.openai.cli_args import make_arg_parser\n"
            "from vllm.utils.argparse_utils import FlexibleArgumentParser\n"
            "p = make_arg_parser(FlexibleArgumentParser())\n"
            "print('\\n'.join(o[2:] for a in p._actions for o in a.option_strings if o.startswith('--')))",
    "sglang": "import argparse\nfrom sglang.srt.server_args import ServerArgs\np = argparse.ArgumentParser()\n"
              "ServerArgs.add_cli_args(p)\nprint('\\n'.join(o[2:] for a in p._actions for o in a.option_strings "
              "if o.startswith('--')))",
}


@dataclass
class Engine:
    name: str
    package: str                        # the Python package of the engine (its source, its version)
    serve: List[str]                    # the command that starts a server, before the model
    title: str = ""                     # for people and prompts
    seqs_flag: str = "max-num-seqs"     # the cap on running requests (prompt examples)
    model_flag: Optional[str] = None    # the flag that names the model (None: the first positional argument)
    port_flag: str = "port"
    tp_flag: str = "tensor-parallel-size"
    dp_flag: str = "data-parallel-size"
    health_path: str = "/health"
    always: List[str] = field(default_factory=list)    # flags every server gets (e.g. SGLang's metrics)
    # The source the kernel tools search and edit (a git checkout at the image's commit, ../<name> by default):
    py_dir: str = "vllm"                                 # its Python package, relative to the checkout
    cuda_dirs: tuple = ("csrc",)                         # CUDA sources the kernel tools can edit
    cuda_jit: bool = False                               # CUDA edits compile at run time (no extension build)
    install_root: Optional[str] = None                   # where checkout files sit in the image (None: site-packages)
    # --run-set flags that serve eagerly, every launch through Python (kernels capture)
    eager: tuple = ("enforce-eager=true", 'compilation-config={"mode":0}')
    # JSON body of POST /start_profile that calls cudaProfilerStart (the trace window of nsys's cudaProfilerApi
    # capture range); None: an empty POST (vLLM, whose --profiler-config picks the CUDA profiler)
    profile_start: Optional[dict] = None
    top_k_off: int = 0  # the top_k that turns top-k sampling off (vLLM: 0 or -1; SGLang rejects 0)
    # vLLM flag -> f(value, all vLLM flags) -> this engine's flags; None for vLLM itself (its flags as they are)
    from_vllm: Optional[Dict[str, Callable]] = None

    def translate(self, flags):
        """A config's vLLM flags in this engine's names; a flag with no equivalent raises a ValueError."""
        if self.from_vllm is None:
            return dict(flags)
        out, missing = {}, []
        for k, v in flags.items():
            if k in self.from_vllm:
                out.update(self.from_vllm[k](v, flags))
            else:
                missing.append(k)
        if missing:
            raise ValueError(f"vLLM flags with no {self.name} equivalent: {', '.join(sorted(missing))} (write a "
                             f"{self.name} config with launch.engine: {self.name} and its own flags)")
        return out

    def gpus(self, flags):
        """The GPUs one server with these flags (this engine's names) uses."""
        if self.name == "sglang":
            tp, pp = int(flags.get("tp-size", 1)), int(flags.get("pp-size", 1))
            dp = 1 if flags.get("enable-dp-attention") else int(flags.get("dp-size", 1))
            return tp * pp * dp
        return int(flags.get("tensor-parallel-size", 1)) * int(flags.get("data-parallel-size", 1)) * \
            int(flags.get("pipeline-parallel-size", 1))

    def installed(self, rel, plat=None):
        """Where a checkout file (vllm/x.py, python/sglang/x.py) is in the serving image."""
        if self.install_root:
            return os.path.join(self.install_root, rel)
        from .platforms import platform
        return os.path.join((plat or platform()).site_packages, rel)

    def module_of(self, rel):
        """The import name of a checkout's .py file (python/sglang/a/b.py -> sglang.a.b)."""
        root = os.path.dirname(self.py_dir)
        rel = rel[len(root) + 1:] if root else rel
        return rel[:-3].replace("/", ".").removesuffix(".__init__")

    def editable(self, rel):
        """Whether the kernel tools can test an edit of this checkout file: Python under py_dir, CUDA in cuda_dirs."""
        if rel.startswith(tuple(d + "/" for d in self.cuda_dirs)):
            return True
        return rel.startswith(self.py_dir + "/") and not rel.endswith((".cu", ".cuh", ".cpp", ".h", ".hpp"))

    def default_src(self):
        """$GENTIC_<NAME>_SRC, else ../<name> next to the repository (vLLM: also --image-src)."""
        from .paths import REPO_ROOT
        env = os.environ.get(f"GENTIC_{self.name.upper()}_SRC")
        if self.name == "vllm":
            env = env or os.environ.get("GENTIC_IMAGE_SRC")
        return env or os.path.join(os.path.dirname(REPO_ROOT), self.name)

    def server_flags(self, image, log=print):
        """The server flags an image of this engine accepts (names without dashes), listed once per image with
        docker and kept under the data folder; None for an engine with no lister."""
        if self.name not in LIST_FLAGS:
            return None
        import re
        import subprocess
        from . import docker
        from .platforms import data_dir
        path = os.path.join(data_dir(), "gentic", "flags", re.sub(r"[^A-Za-z0-9_.-]+", "_", image) + ".txt")
        if not os.path.isfile(path):
            log(f"[{self.name}] listing the server flags of {image}")
            out = subprocess.run(docker.run_args(image, gpus="none", entrypoint="python3") +
                                 ["-c", LIST_FLAGS[self.name]], capture_output=True, text=True, check=True).stdout
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(out)
        with open(path, encoding="utf-8") as f:
            return {line.strip() for line in f if line.strip()}

    def serve_args(self, model, port=None):
        """The start of the server's command line: the serve command, the model, the port and the flags every server
        gets; the run's flags follow (parameter_args)."""
        args = list(self.serve) + ([f"--{self.model_flag}", model] if self.model_flag else [model])
        if port is not None:
            args += [f"--{self.port_flag}", str(port)]
        return args + list(self.always)


ENGINES = {
    "vllm": Engine(name="vllm", package="vllm", title="vLLM", serve=["vllm", "serve"]),
    "sglang": Engine(
        name="sglang", package="sglang", title="SGLang", seqs_flag="max-running-requests",
        serve=["sglang", "serve"], model_flag="model-path",
        # Python kernels (Triton, TileLang) under python/sglang; CUDA kernels JIT-compiled from kernels/jit/csrc (the
        # precompiled sgl_kernel library is not editable); the image has the checkout at /sgl-workspace/sglang
        py_dir="python/sglang", cuda_dirs=("python/sglang/kernels/jit/csrc",), cuda_jit=True,
        install_root="/sgl-workspace/sglang", eager=("disable-cuda-graph=true",),
        tp_flag="tp-size", dp_flag="dp-size",
        always=["--enable-metrics"], profile_start={"activities": ["CUDA_PROFILER"]}, top_k_off=-1,
        from_vllm={
            "tensor-parallel-size": _sglang_tp,
            "data-parallel-size": _sglang_dp,
            "pipeline-parallel-size": _same("pp-size"),
            "enable-expert-parallel": _expert_parallel,
            "max-num-seqs": _same("max-running-requests"),
            "max-num-batched-tokens": _same("chunked-prefill-size"),
            "max-model-len": _same("context-length"),
            "gpu-memory-utilization": _same("mem-fraction-static"),
            "trust-remote-code": _same("trust-remote-code"),
            "served-model-name": _same("served-model-name"),
            "kv-cache-dtype": _same("kv-cache-dtype"),
            "quantization": _same("quantization"),
            "dtype": _same("dtype"),
            "seed": _same("random-seed"),
            "enforce-eager": lambda v, f: {"disable-cuda-graph": True} if v else {},
            "enable-prefix-caching": lambda v, f: {} if v else {"disable-radix-cache": True},
            "no-enable-prefix-caching": lambda v, f: {"disable-radix-cache": True} if v else {},
        }),
}


def name_of(server_config=None, name=None):
    """The engine a run uses: `name` (--engine), else $GENTIC_ENGINE, else the config's launch.engine, else vllm."""
    name = name or os.environ.get("GENTIC_ENGINE") or \
        ((server_config or {}).get("launch") or {}).get("engine") or DEFAULT
    if name not in ENGINES:
        raise KeyError(f"unknown engine {name!r} (engines: {', '.join(ENGINES)})")
    return name


def engine(server_config=None, name=None) -> Engine:
    return ENGINES[name_of(server_config, name)]


def require_vllm(name, what):
    """Tools that only work on vLLM (--image-src: building an image from a vLLM source) stop on another engine."""
    if name_of(name=name) != "vllm":
        raise NotImplementedError(f"{what} works on vLLM only; this run serves {name}")
