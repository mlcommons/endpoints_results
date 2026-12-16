"""Quick check of an 8x MI300X node for the DeepSeek-R1 dp8 server, printed next to our node's results.

Run it with scripts/node_check.sh (same vLLM image as run_benchmark.sh, about 1 minute, GPUs idle).
On all 8 GPUs at once it measures:
  - all-gather and reduce-scatter sized like one MoE layer of the dp8 server (bf16, hidden size 7168). The
    dp8 server runs both at every MoE layer to move tokens between GPUs; on our node they take about 18% of
    GPU time at Offline load, where each GPU holds about 1,024 tokens per step;
  - all-reduce sized like a tp8 decode step at concurrency 45;
  - bf16 GEMM throughput after 15 s of full load (the clocks the GPUs hold under their power cap and cooling);
  - HBM copy bandwidth, pinned host-to-GPU copy bandwidth, and Python single-thread speed (vLLM's scheduler).
Each result is the median over the 8 GPUs, with the range from the slowest to the fastest GPU (the dp8
server runs all GPUs in lockstep, so the slowest one sets the pace), and its speed relative to our node.
"""

import os
import time

import torch
import torch.distributed as dist

HIDDEN = 7168
# Our node: Supermicro AS-8125GS-TNMR2, 8x MI300X (750 W), 2x AMD EPYC 9534, AMD GPU Driver 30.30.1,
# vllm/vllm-openai-rocm:v0.31.0. Medians over the 8 GPUs, measured 2026-10-27.
OURS = {
    "all_gather 128 tok/GPU": 82.3, "reduce_scatter 128 tok/GPU": 85.9,
    "all_gather 512 tok/GPU": 200.6, "reduce_scatter 512 tok/GPU": 210.1,
    "all_gather 1024 tok/GPU": 363.0, "reduce_scatter 1024 tok/GPU": 376.8,
    "all_reduce 90 tok (tp8, c45)": 55.6,
    "bf16 GEMM 8192^3, after 15 s": 646.2,
    "HBM copy 4 GiB": 3917.1,
    "host-to-GPU pinned 1 GiB": 57.5,
    "Python loop 10M": 304.6,
}


def timed(fn, iters, warm=5):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters


def main():
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    dev = torch.device("cuda", torch.cuda.current_device())
    rows = []  # (test, value, unit, higher is better, bus bandwidth in GB/s or None)

    for tokens in (128, 512, 1024):
        n = tokens * HIDDEN
        x = torch.randn(n, dtype=torch.bfloat16, device=dev)
        big = torch.empty(n * world, dtype=torch.bfloat16, device=dev)
        t = timed(lambda: dist.all_gather_into_tensor(big, x), 40)
        rows.append((f"all_gather {tokens} tok/GPU", t * 1e6, "us", False, big.numel() * 2 / t * (world - 1) / world / 1e9))
        src = torch.randn(n * world, dtype=torch.bfloat16, device=dev)
        t = timed(lambda: dist.reduce_scatter_tensor(x, src), 40)
        rows.append((f"reduce_scatter {tokens} tok/GPU", t * 1e6, "us", False, src.numel() * 2 / t * (world - 1) / world / 1e9))
    y = torch.randn(90 * HIDDEN, dtype=torch.bfloat16, device=dev)
    t = timed(lambda: dist.all_reduce(y), 200)
    rows.append(("all_reduce 90 tok (tp8, c45)", t * 1e6, "us", False, y.numel() * 2 / t * 2 * (world - 1) / world / 1e9))
    del x, big, src, y

    # Sustained GEMM: 15 s of back-to-back bf16 8192^3 on every GPU, then measure 5 s.
    a = torch.randn(8192, 8192, dtype=torch.bfloat16, device=dev)
    b = torch.randn(8192, 8192, dtype=torch.bfloat16, device=dev)
    c = torch.empty(8192, 8192, dtype=torch.bfloat16, device=dev)
    dist.barrier()
    end = time.perf_counter() + 15
    while time.perf_counter() < end:
        for _ in range(50):
            torch.mm(a, b, out=c)
        torch.cuda.synchronize()
    n_mm, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < 5:
        for _ in range(50):
            torch.mm(a, b, out=c)
        torch.cuda.synchronize()
        n_mm += 50
    rows.append(("bf16 GEMM 8192^3, after 15 s", 2 * 8192**3 * n_mm / (time.perf_counter() - t0) / 1e12, "TFLOP/s", True, None))
    del a, b, c

    s = torch.empty(2 * 1024**3, dtype=torch.bfloat16, device=dev)  # 4 GiB; read + write counted
    d = torch.empty_like(s)
    t = timed(lambda: d.copy_(s), 20)
    rows.append(("HBM copy 4 GiB", 2 * s.numel() * 2 / t / 1e9, "GB/s", True, None))
    del s, d

    h = torch.empty(512 * 1024**2, dtype=torch.bfloat16, pin_memory=True)  # 1 GiB, all GPUs at once
    g = torch.empty(h.numel(), dtype=torch.bfloat16, device=dev)
    t = timed(lambda: g.copy_(h, non_blocking=True), 10)
    rows.append(("host-to-GPU pinned 1 GiB", h.numel() * 2 / t / 1e9, "GB/s", True, None))

    t = time.perf_counter()
    acc = 0
    for i in range(10_000_000):
        acc += i & 7
    rows.append(("Python loop 10M", (time.perf_counter() - t) * 1e3, "ms", False, None))

    gathered = [None] * world
    dist.all_gather_object(gathered, rows)
    if rank == 0:
        p = torch.cuda.get_device_properties(0)
        print(f"torch {torch.__version__}, HIP {torch.version.hip}, {p.gcnArchName}, {p.multi_processor_count} CUs, {world} GPUs")
        print(f"{'test':30s} {'this node':>10s} {'':7s} {'slowest to fastest GPU':>24s} {'ours':>10s} {'speed vs ours':>14s}")
        for i, (name, _, unit, higher, _) in enumerate(rows):
            vals = sorted(r[i][1] for r in gathered)
            med, ours = vals[len(vals) // 2], OURS[name]
            slow, fast = (vals[0], vals[-1]) if higher else (vals[-1], vals[0])
            pct = 100 * (med / ours if higher else ours / med)
            line = f"{name:30s} {med:10.1f} {unit:7s} {f'{slow:.1f} to {fast:.1f}':>24s} {ours:10.1f} {pct:13.0f}%"
            bw = rows[i][4]
            if bw is not None:
                line += f"   bus bandwidth {sorted(r[i][4] for r in gathered)[len(vals) // 2]:.0f} GB/s"
            if pct < 85:
                line += "   <-- slower than ours"
            print(line)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
