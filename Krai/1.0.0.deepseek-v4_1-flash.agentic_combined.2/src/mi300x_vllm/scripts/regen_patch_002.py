#!/usr/bin/env python3
"""Regenerate patches/002-moe-a16w4-gfx942-gluon-dequant/files from the aiter branch
hasith/moe-a16w4-gfx942-dequant (worktree WT), i.e. backport the branch's three wrapper hunks onto the
pinned image's aiter v0.1.24.post1 wrapper and copy the kernel with the one import path that moved on main.
Also refreshes patch.diff.  Usage: [PATCH=<id>] [AITER_REF=<ref>] scripts/regen_patch_002.py [--check]  (--check: fail if files would change)"""
import difflib, os, subprocess, sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WT = os.environ.get("AITER_WT", "/home/hasith/aiter-wt-moe-a16w4")
# PATCH: target patch dir (default 002); AITER_REF: git ref of the branch to read the sources from (default:
# the commit frozen into 002, so --check stays meaningful after the branch moves on; use HEAD for a new patch)
PATCH = os.environ.get("PATCH", "002-moe-a16w4-gfx942-gluon-dequant")
REF = os.environ.get("AITER_REF", "75331df13" if PATCH.startswith("002-") else "HEAD")
P = f"{REPO}/patches/{PATCH}"
ORIG = f"{REPO}/patches/002-moe-a16w4-gfx942-gluon-dequant/orig/moe_op_gemm_a16w4.py"


def src(rel):
    return subprocess.check_output(["git", "-C", WT, "show", f"{REF}:aiter/ops/triton/{rel}"], text=True)

SP = "usr/local/lib/python3.12/dist-packages/aiter/ops/triton"
KERNEL_REL = "_gluon_kernels/gfx942/moe/moe_op_gemm_a16w4.py"
WRAPPER_REL = "moe/moe_op_gemm_a16w4.py"
check = "--check" in sys.argv

# 1. kernel: identical to the branch except the pid_grid import (common/ does not exist in v0.1.24.post1)
kernel = src(KERNEL_REL).replace(
    "from aiter.ops.triton._triton_kernels.common.pid_preprocessing import pid_grid",
    "from aiter.ops.triton.utils._triton.pid_preprocessing import pid_grid",
)

# 2. wrapper: the image's wrapper (patches/.../orig, == microbench/moe_op_gemm_a16w4.orig.py) + the branch's hunks
main = src(WRAPPER_REL)
s = open(ORIG).read()


def rep(old, new, count=1):
    global s
    assert old in s, old[:80]
    s = s.replace(old, new, count)


rep('''from aiter.ops.triton._gluon_kernels.gfx950.moe.moe_op_gemm_a16w4 import (
    _moe_gemm_a16w4_swizzle as _moe_gemm_a16w4_gluon_gfx950_swizzle,
)''', '''from aiter.ops.triton._gluon_kernels.gfx942.moe.moe_op_gemm_a16w4 import (
    _moe_gemm_a16w4_gfx942 as _moe_gemm_a16w4_gluon_gfx942,
)
from aiter.ops.triton._gluon_kernels.gfx942.moe.moe_op_gemm_a16w4 import (
    gfx942_a16w4_layouts,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe.moe_op_gemm_a16w4 import (
    _moe_gemm_a16w4_swizzle as _moe_gemm_a16w4_gluon_gfx950_swizzle,
)''')
rep('_GLUON_SUPPORTED_ARCHS = ("gfx1250", "gfx950")', '_GLUON_SUPPORTED_ARCHS = ("gfx1250", "gfx950", "gfx942")')
if "\nimport os\n" not in s:
    rep("import itertools\n", "import itertools\nimport os\n")
# config function + layout cache, taken verbatim from the branch
a = main.index("def get_kernel_config_gluon_gfx942("); b = main.index("def get_kernel_config_gluon_gfx1250(")
cfg_block = main[a:b]
engage = '''@lru_cache(maxsize=256)
def _gluon_engaged_once(n, k, config_items):
    # overlay-only engagement marker (patches/002-moe-a16w4-gfx942-gluon-dequant): one line per shape in the server log
    import sys as _s
    config = dict(config_items)
    cfg = {kk: config[kk] for kk in ("block_m", "block_n", "block_k", "num_warps")}
    print(f"[moe-gluon-a16w4] ENGAGED _moe_gemm_a16w4_gfx942 key=(n={n},k={k},block_m={config['block_m']}) cfg={cfg}", file=_s.stderr, flush=True)


'''
cfg_block = cfg_block.replace("@lru_cache(maxsize=64)\ndef _gfx942_layouts_cached", engage + "@lru_cache(maxsize=64)\ndef _gfx942_layouts_cached")
rep("def get_kernel_config_gluon_gfx1250(m, n, k, routing_data):", cfg_block + "def get_kernel_config_gluon_gfx1250(m, n, k, routing_data):")
# dispatch hunk (verbatim from the branch)
a = main.index('        elif get_arch() == "gfx942":\n            # Gluon kernel'); b = main.index('        elif get_arch() == "gfx950":', a)
rep('''        if get_arch() == "gfx1250":
            config = get_kernel_config_gluon_gfx1250(M, N, K, routing_data)
        elif get_arch() == "gfx950":''', '''        if get_arch() == "gfx1250":
            config = get_kernel_config_gluon_gfx1250(M, N, K, routing_data)
''' + main[a:b] + '''        elif get_arch() == "gfx950":''')
# launch hunk: branch version minus expert_map (absent in v0.1.24.post1) plus the engagement call
a = main.index('    if backend == "gluon" and get_arch() == "gfx942":'); b = main.index('    elif backend == "gluon":\n        if get_arch() == "gfx1250":')
launch = (main[a:b].replace("            expert_map,\n", "            None,\n").replace("            expert_map is not None,\n", "            False,\n")
          .replace('    if backend == "gluon" and get_arch() == "gfx942":\n', '    if backend == "gluon" and get_arch() == "gfx942":\n        _gluon_engaged_once(N, K, tuple(sorted(config.items())))\n'))
rep('''    if backend == "gluon":
        if get_arch() == "gfx1250":
            _moe_gemm_a16w4_gluon[(grid,)](''', launch + '''    elif backend == "gluon":
        if get_arch() == "gfx1250":
            _moe_gemm_a16w4_gluon[(grid,)](''')
wrapper = s

out = {f"{P}/files/{SP}/{KERNEL_REL}": kernel, f"{P}/files/{SP}/{WRAPPER_REL}": wrapper,
       f"{P}/files/{SP}/_gluon_kernels/gfx942/__init__.py": "", f"{P}/files/{SP}/_gluon_kernels/gfx942/moe/__init__.py": ""}
orig = open(ORIG).read().splitlines(keepends=True)
diff = "".join(difflib.unified_diff(orig, wrapper.splitlines(keepends=True), "orig/moe_op_gemm_a16w4.py", f"files/{SP}/{WRAPPER_REL}"))
diff += "".join(difflib.unified_diff([], kernel.splitlines(keepends=True), "/dev/null", f"files/{SP}/{KERNEL_REL}"))
out[f"{P}/patch.diff"] = diff
changed = [f for f, c in out.items() if not os.path.exists(f) or open(f).read() != c]
if check:
    print("in sync" if not changed else "OUT OF SYNC: " + ", ".join(os.path.relpath(f, P) for f in changed)); sys.exit(1 if changed else 0)
for f, c in out.items():
    os.makedirs(os.path.dirname(f), exist_ok=True); open(f, "w").write(c)
print("regenerated:", ", ".join(os.path.relpath(f, P) for f in changed) or "(no changes)")
