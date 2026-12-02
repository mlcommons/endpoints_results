"""GPU vendors and clusters: every hardware- or site-specific value of the libraries, in one place.

    from common.platforms import platform, cluster
    platform().docker_gpu_args("4")    # ["--gpus", '"device=4"'] on NVIDIA
    cluster().gpus["bench"]            # "4"

A platform is a GPU vendor (nvidia, amd). A cluster (clusters.yaml, $GENTIC_CLUSTER) is a site:
its platform, data folder, profiler installs, GPU roles and Slurm arguments. Code that needs something a platform
does not have yet calls `platform().require(feature)`, which raises a NotImplementedError saying what to add where.
"""
from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
CLUSTERS = os.path.join(HERE, "clusters.yaml")
NEW_HARDWARE = "see docs/README_DEV.md, section 'New hardware or cluster'"


# Executable of a profiler inside its install folder (the cluster's tools: entry), mounted at /opt/<tool>; None: the
# serving image has it on its PATH (ROCm images ship rocprofv3 with their ROCm), so nothing is mounted
TOOL_BIN = {"nsys": "target-linux-x64/nsys", "ncu": "ncu", "rocprofv3": None}


@dataclass
class Pin:
    """A named engine build: its serving image, its engine (common.engines), and for vLLM the repository Dockerfile
    that builds it (its ARG VLLM_COMMIT is the vLLM commit the kernel tools edit)."""
    image: str
    dockerfile: Optional[str] = None  # under src/benchmarking/docker/
    engine: str = "vllm"
    commit: Optional[str] = None      # the engine's source commit in the image, when no Dockerfile gives it


# Engine source paths of any vendor's kernel copies (kernels find ranks them after shared code, own_sources aside)
VENDOR_SOURCES = r"rocm|/amd/|xpu|tpu|/cpu/|npu|musa"


@dataclass
class Platform:
    name: str
    pins: Dict[str, Pin]                # named builds: a run picks one (--pin, launch.vllm_pin), else default_pin
    default_pin: str                    # vLLM's; another engine's default is its first pin
    visible_devices: str                # environment variable that selects GPUs
    trace_tool: Optional[str]           # timeline profiler of `benchmarking quick --profile` / MLPerf profile runs
    counter_tool: Optional[str]         # per-kernel hardware counters (`kernels profile`)
    build_arch: Optional[str]           # architecture of rebuilt vLLM extensions (`kernels build`)
    build_device: Optional[str]         # VLLM_TARGET_DEVICE of the build
    extension_targets: Dict[str, str] = field(default_factory=dict)  # CMake source list -> extension target
    trace_args: List[str] = field(default_factory=list)   # the trace tool's arguments: the benchmark window only
    vllm_profiler: Optional[str] = None  # vLLM --profiler-config profiler that opens and closes that window
    trace_site: Optional[str] = None     # folder put first on a traced server's PYTHONPATH (its sitecustomize)
    trace_serve_args: List[str] = field(default_factory=list)  # `vllm serve` flags of a traced server
    # Library caches inside the image's (read-only) site-packages that a user container must be able to write:
    # {environment variable that moves the cache: its folder under site-packages}; docker.run_args gives each a copy
    writable_caches: Dict[str, str] = field(default_factory=dict)
    container_env: Dict[str, str] = field(default_factory=dict)  # environment of every GPU container
    compiled_flag: str = "--cuda"        # gentic-auto's flag for csrc kernels on this vendor
    compiler_note: str = "with nvcc"     # how csrc is compiled, for the kernel agent's prompt
    own_sources: str = ""                # regex of engine source paths of this vendor's kernel copies (kernels find)
    levers: str = ""                     # regex of serving levers that exist on this vendor only (hyper suggest)
    site_packages: str = "/usr/local/lib/python3.12/dist-packages"  # where the image installs vllm/

    @property
    def serving_image(self):
        """The default pin's image (also runs micro-benchmarks and builds)."""
        return self.pins[self.default_pin].image

    def default(self, engine="vllm"):
        """The default pin of an engine."""
        if engine == "vllm":
            return self.default_pin
        names = [n for n, p in self.pins.items() if p.engine == engine]
        if not names:
            raise NotImplementedError(f"no {engine} pin on {self.name}: add one to PLATFORMS in {__file__}")
        return names[0]

    def image(self, pin=None, engine="vllm"):
        """The serving image of a pin (None: the engine's default one); a pin of another engine raises."""
        pin = pin or self.default(engine)
        if pin not in self.pins:
            raise KeyError(f"no pin {pin!r} on {self.name} (pins: {', '.join(self.pins)})")
        if self.pins[pin].engine != engine:
            raise ValueError(f"pin {pin!r} is a {self.pins[pin].engine} build, not {engine}")
        return self.pins[pin].image

    def pin_of(self, image):
        """The pin name of an image, or None."""
        return next((name for name, p in self.pins.items() if p.image == image), None)

    @property
    def arch_tag(self):
        """Short architecture name for prompts and knowledge-base tags (9.0a -> sm90)."""
        if self.name == "nvidia" and self.build_arch:
            return "sm" + "".join(c for c in self.build_arch if c.isdigit())
        return self.build_arch or self.name

    def docker_gpu_args(self, gpus=None) -> List[str]:
        """`docker run` arguments that give a container these GPUs (all when None)."""
        if self.name == "nvidia":
            return ["--gpus", f'"device={gpus}"' if gpus is not None else "all"]
        if self.name == "amd":
            args = ["--device=/dev/kfd", "--device=/dev/dri", "--group-add=video", "--security-opt",
                    "seccomp=unconfined"] + [f"--group-add={g}" for g in render_groups()]
            return args + (["-e", f"HIP_VISIBLE_DEVICES={gpus}"] if gpus is not None else [])
        raise NotImplementedError(f"docker GPU arguments for {self.name}: {NEW_HARDWARE}")

    def trace_output(self, folder):
        """The trace tool's output arguments for a trace written into `folder`, before the traced command: nsys writes
        folder/trace.nsys-rep; rocprofv3 one rocpd database per process under folder/rocpd/ (and needs `--`)."""
        if self.trace_tool == "rocprofv3":
            return ["-d", os.path.join(folder, "rocpd"), "-o", "trace_%pid%", "--"]
        return ["-o", os.path.join(folder, "trace")]

    def trace_env(self, folder):
        """Environment of a traced server: rocprofv3 buffers into its temporary folder, by default the working
        directory (the image's /app, which a user container cannot write: the engine dies at the first flush), and
        vLLM's workers get the time to write their databases when they exit."""
        return {"ROCPROF_TMPDIR": folder, "VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS": "600"} \
            if self.trace_tool == "rocprofv3" else {}

    def vendor_lever(self, text):
        """The first lever of another vendor named in `text` (a trial's flag, key and value), or None."""
        for other in PLATFORMS.values():
            if other.name != self.name and other.levers:
                m = re.search(other.levers, text, re.I)
                if m:
                    return other.name, m.group(0)
        return None

    def require(self, feature):
        """The value of `feature` (trace_tool, counter_tool, build_arch, ...), or a clear NotImplementedError."""
        value = getattr(self, feature)
        if not value:
            raise NotImplementedError(f"{feature} is not available on {self.name} yet: {NEW_HARDWARE}")
        return value


def render_groups():
    """Groups owning the host's GPU render nodes besides video (render on Ubuntu 22.04): a container running as a user
    sees no GPU without them."""
    gids = {os.stat(p).st_gid for p in glob.glob("/dev/dri/renderD*")}
    return sorted(str(g) for g in gids if g != 44)  # 44: video, added by name


PLATFORMS = {
    "nvidia": Platform(
        name="nvidia",
        # The nightly build is the default; v0.30.0 is the MLPerf Endpoints v1.0 submission's (its configs pin it).
        # SGLang: the upstream release image (CUDA 13; driver 580+)
        pins={"nightly": Pin("wongcannan/vllm-6e780d14-nsys-withsrc:v1.0", "vllm_server_nightly.dockerfile"),
              "v0.30.0": Pin("wongcannan/vllm-v0.30.0-nsys-withsrc:v1.0", "vllm_server.dockerfile"),
              "sglang-v0.5.22": Pin("lmsysorg/sglang:v0.5.22", engine="sglang",
                                    commit="baa9befa381511cd4d56f83980951e5a45fffc6d"),
              # InferenceX's AgentX builds on H200 (the AgentX configs' pins): vLLM v0.32.0 (published with digest
              # sha256:befccf0e7e40...) and SGLang's nightly of 2026-10-13; upstream images, nsys from the host
              "v0.32.0": Pin("vllm/vllm-openai:v0.32.0", commit="5df63a7203cdb9328d824a27b682e77c7b9928be"),
              "sglang-nightly-20261013": Pin("lmsysorg/sglang:nightly-dev-cu13-20261013-7224fce1", engine="sglang",
                                             commit="7224fce1b5e488c9916f20ec0556d696e595d512")},
        default_pin="nightly",
        visible_devices="CUDA_VISIBLE_DEVICES",
        trace_tool="nsys", counter_tool="ncu",
        build_arch=os.environ.get("GENTIC_CUDA_ARCH", "9.0a"), build_device="cuda",
        extension_targets={"VLLM_MOE_EXT_SRC": "_moe_C_stable_libtorch", "VLLM_STABLE_EXT_SRC": "_C_stable_libtorch"},
        trace_args=["profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none", "--cuda-graph-trace=node",
                    "--trace-fork-before-exec=true", "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
                    "--force-overwrite=true"],
        vllm_profiler="cuda",
        levers=r"humming|marlin|flashinfer|deep_?gemm|cutlass|trtllm|nvfp4|flashmla|cuda_graph_trace|nvlink"),
    # MI300X (gfx942). The nightly ROCm image (ROCm SDK 10.0, AITER) has rocprofv3 on its PATH: traces are rocpd
    # SQLite databases of the benchmark window. Hardware counters (rocprof-compute) are not wired up.
    "amd": Platform(
        name="amd",
        pins={"nightly": Pin("vllm/vllm-openai-rocm:nightly-rocm100-5555a2d8f7116b2b4877f66516f4128176cf722a",
                             commit="5555a2d8f7116b2b4877f66516f4128176cf722a"),
              "v0.24.0": Pin("vllm/vllm-openai-rocm:v0.24.0"),
              # InferenceX's AgentX build on MI300X / MI325X (published with digest sha256:14f6a575e1fb...; ROCm 7.2.3,
              # rocprofv3 1.3.2 on its PATH)
              "v0.32.0": Pin("vllm/vllm-openai-rocm:v0.32.0", commit="5df63a7203cdb9328d824a27b682e77c7b9928be")},
        default_pin="nightly",
        visible_devices="HIP_VISIBLE_DEVICES",
        trace_tool="rocprofv3", counter_tool=None,
        build_arch=os.environ.get("GENTIC_ROCM_ARCH", "gfx942"), build_device="rocm",
        # hipified at build time: csrc/rocm (skinny GEMMs, paged attention) -> _rocm_C, quick all-reduce -> _C, the
        # MoE and stable-ABI lists as on CUDA; a header or unlisted file falls back to the last one, _rocm_C
        extension_targets={"VLLM_EXT_SRC": "_C", "VLLM_MOE_EXT_SRC": "_moe_C_stable_libtorch",
                           "VLLM_STABLE_EXT_SRC": "_C_stable_libtorch", "VLLM_ROCM_EXT_SRC": "_rocm_C"},
        # rocprofv3 (1.3, in the image):
        # - window: the benchmark only. vLLM's "cuda" profiler calls torch.cuda.profiler.start / stop, which
        #   rocprof_site/sitecustomize.py turns into roctxProfilerResume / Pause, the --selected-regions window;
        # - --disable-signal-handlers: SIGTERM reaches vLLM, which shuts its processes down, and each process writes
        #   its database as it exits (rocprofv3's own handler waits for children vLLM is never told to stop); vLLM
        #   gets 600 s for it (trace_serve_args, trace_env) instead of killing its engine after 15 s, workers after 5;
        # - no --hip-runtime-trace: it segfaults writing a vLLM server's HIP API records at exit (stringifying
        #   hipModuleGetFunction's arguments), before the kernel table, so nothing usable is left.
        trace_args=["--kernel-trace", "--marker-trace", "--memory-copy-trace",
                    "--hip-graph-trace", "--selected-regions", "--disable-signal-handlers", "--output-format", "rocpd"],
        trace_serve_args=["--shutdown-timeout", "600"],
        vllm_profiler="cuda", trace_site=os.path.join(HERE, "rocprof_site"),
        # AITER compiles FlyDSL kernels into site-packages/aiter/jit/flydsl_cache (6,245 shipped with the image)
        writable_caches={"FLYDSL_RUNTIME_CACHE_DIR": "aiter/jit/flydsl_cache"},
        # a GPU fault dumps the whole GPU (hundreds of MB) into the working directory, often the repository's src/
        container_env={"HSA_COREDUMP_PATTERN": "/tmp/gpucore.%p"},
        compiled_flag="--rocm",
        compiler_note=("as CUDA hipified by vLLM's build, with hipcc (HIP; a wavefront is 64 lanes: never assume "
                       "32-lane warps in shuffles, ballots or masks)"),
        own_sources=r"rocm|/amd/|aiter",
        # ck_: Composable Kernel (ck_moe, use_ck_...), never after a letter: block_size, disable_eagle_block_drop
        # (every DSpark config), pack_strategy are not AMD's
        levers=r"aiter|VLLM_ROCM_|rocm|hipblaslt|(?<![a-z])ck_|quick_?reduce"),
}


@dataclass
class Cluster:
    name: str
    platform: str
    data_dir: str
    gpu: str = ""  # the GPU model, for prompts and knowledge-base tags (e.g. "NVIDIA H200")
    tools: Dict[str, str] = field(default_factory=dict)
    gpus: Dict[str, str] = field(default_factory=dict)
    mounts: List[str] = field(default_factory=list)  # host folders every container sees read-only, at the same path
    slurm: List[str] = field(default_factory=list)

    def tool_dir(self, tool):
        """Host install folder of a profiler: $GENTIC_<TOOL>_DIR, else the newest match of the cluster's glob."""
        env = f"GENTIC_{tool.upper()}_DIR"
        if os.environ.get(env):
            return os.environ[env]
        pattern = self.tools.get(tool)
        found = sorted(glob.glob(pattern)) if pattern else []
        if not found:
            raise FileNotFoundError(f"no {tool} install for cluster {self.name} ({pattern or 'none configured'}): "
                                    f"set {env} or tools.{tool} in {CLUSTERS}")
        return found[-1]

    def tool_exe(self, tool):
        """The host executable of a profiler (e.g. to export a trace after the run)."""
        return os.path.join(self.tool_dir(tool), TOOL_BIN[tool])


def load_clusters(path=CLUSTERS) -> Dict[str, Cluster]:
    import yaml
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return {name: Cluster(name=name, **{k: v for k, v in c.items() if v is not None}) for name, c in raw.items()}


def cluster(name=None) -> Cluster:
    """The cluster this runs on: `name`, else $GENTIC_CLUSTER, else hpe."""
    clusters = load_clusters()
    name = name or os.environ.get("GENTIC_CLUSTER", "hpe")
    if name not in clusters:
        raise KeyError(f"unknown cluster {name!r}: add it to {CLUSTERS} (known: {', '.join(clusters)})")
    return clusters[name]


def platform(name=None) -> Platform:
    """A GPU vendor: `name`, else the current cluster's."""
    name = name or cluster().platform
    if name not in PLATFORMS:
        raise NotImplementedError(f"platform {name!r}: {NEW_HARDWARE}")
    return PLATFORMS[name]


def data_dir(platform_name=None) -> str:
    """Large storage for a platform: $GENTIC_DATA_DIR, else the current cluster's when it has this platform, else
    the first cluster with it (so MLPerf configs of another vendor keep their own data folder)."""
    if os.environ.get("GENTIC_DATA_DIR"):
        return os.environ["GENTIC_DATA_DIR"]
    here = cluster()
    if platform_name in (None, here.platform):
        return here.data_dir
    for c in load_clusters().values():
        if c.platform == platform_name:
            return c.data_dir
    raise KeyError(f"no cluster with platform {platform_name!r} in {CLUSTERS}")


def tools_dir() -> str:
    """Tools gentic installs on the data storage (CMake / Ninja for the kernel builds, the AgentX client)."""
    return os.path.join(data_dir(), "gentic", "tools")


def cache_dir() -> str:
    """Library caches gentic keeps on the data storage (common.docker.writable_caches: AMD's AITER FlyDSL kernels)."""
    return os.path.join(data_dir(), "gentic", "cache")
