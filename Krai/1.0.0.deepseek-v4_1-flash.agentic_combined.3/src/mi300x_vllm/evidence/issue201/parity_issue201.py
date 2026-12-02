#!/usr/bin/env python3
"""GPU parity evidence for the gfx942 a16w4 MoE kernel stack (patches 002/004/005/007) as baked into a frozen image.

Answers mlcommons/endpoints_submissions#201. Runs inside the frozen serving image (no overlays) on one GPU, with the
DeepSeek-V4.1-Flash snapshot mounted read-only. Three tests:

T1  Exhaustive dequant domain. Identity readout (X = I, so Y[k, n] = W[k, n]) through the shipped wrapper with
    backend=None (what vLLM passes), one e8m0 value per output column (all 256 values, so an out-of-range value can only
    corrupt its own column), random fp4 bytes (all 16 codes per column). Every serving K (5120 gate-up, 640 TP4 down,
    1152 TP2 down) x every routing block_m (16/32/64/128) and both block_n variants. Compared bitwise with the exact
    torch dequant bf16(e2m1 * 2^(e8m0-127)); the stock Triton kernel (backend="triton") is run on the same inputs.
    A second pass uses random per-(32-K group, n) scales in [3, 222] to exercise the per-group scale mapping.
T2  Real checkpoint, identity readout. Every routed expert of the selected layers, every TP slice the submission served
    (2x TP4: intermediate 576 per rank padded to 640 by patch 004; 4x TP2: 1152 per rank, no padding), in vLLM's exact
    tensor layout (gate/up interleaved, (E, K/2, N) view with stride(-2) == 1, zero-filled padding with e8m0 0), every
    block_m. Bitwise vs the exact dequant; the padded region (e8m0 0, fp4 code 0) must read out as exactly 0.
T3  End-to-end MoE block with real weights and routing at serving token counts (gate-up + SwiGLU -> down with
    scatter/gammas), shipped kernel vs exact fp32 oracle (unpadded weights), vs the stock Triton kernel on the same
    inputs, and pad 128 (patch 004) vs pad 256 (stock vLLM): relative error and bitwise-agreement fractions.

    python3 parity_issue201.py --model /model --out /out [--layers 0,39 --mtp 0] [--t2-experts all]
"""
import argparse, hashlib, json, math, os, sys, time

import torch
import triton

import aiter.ops.triton.moe.moe_op_gemm_a16w4 as moe_mod
from aiter.ops.triton.moe.moe_op_gemm_a16w4 import moe_gemm_a16w4, moe_gemm_torch
from aiter.ops.triton.moe.moe_routing.routing import routing

HIDDEN, INTER, E_TOTAL, TOPK, SWIGLU_LIMIT = 5120, 2304, 384, 6, 10.0
LAYOUTS = {  # name -> (ranks, intermediate per rank, padded intermediate as served)
    "tp4": (4, 576, 640),   # 2x TP4 replicas, C32-C384 (patch 004: 128-aligned)
    "tp2": (2, 1152, 1152),  # 4x TP2 replicas, C512 (already 128-aligned)
}
BMS = (16, 32, 64, 128)
DEV = "cuda"
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])

# record the config the wrapper picks for every Gluon launch
_SEEN_CFG = []
_orig_cfg = moe_mod.get_kernel_config_gluon_gfx942


def _logged_cfg(m, n, k, routing_data):
    cfg = _orig_cfg(m, n, k, routing_data)
    _SEEN_CFG.append({kk: cfg[kk] for kk in ("block_m", "block_n", "block_k", "num_warps")} | {"n": n, "k": k})
    return cfg


moe_mod.get_kernel_config_gluon_gfx942 = _logged_cfg


def dequant_exact(w, sc):
    """w (E, K/2, N) uint8 (low nibble = lower K), sc (E, K/32, N) uint8 e8m0 -> exact values (E, K, N) float32."""
    E, K2, N = w.shape
    lut = E2M1.to(w.device)
    vals = torch.stack([lut[(w & 0xF).long()], lut[(w >> 4).long()]], dim=2).reshape(E, 2 * K2, N)
    scale = torch.ldexp(torch.ones_like(sc, dtype=torch.float32), sc.to(torch.int32) - 127).repeat_interleave(32, dim=1)
    return vals * scale


def bits(t):
    return t.contiguous().view(torch.int16)


def bitwise_mismatch(got_bf16, ref_bf16):
    """Elementwise mismatch mask; +0 and -0 are treated as equal (a sign-of-zero difference cannot change a sum that has
    any non-zero term); counted separately by the caller."""
    eq = bits(got_bf16) == bits(ref_bf16)
    both_zero = (got_bf16 == 0) & (ref_bf16 == 0)
    return ~(eq | both_zero)


def route_all_to_expert0(m, bm):
    """Routing with all m tokens on expert 0, number of (dummy) experts chosen so the heuristic picks block_m = bm."""
    e_rt = max(2, math.ceil(m / bm))
    logits = torch.zeros(m, e_rt, device=DEV)
    logits[:, 0] = 10.0
    rd, gather, scatter = routing(logits, 1, sm_first=False)
    assert rd.block_m == bm, (m, bm, e_rt, rd.block_m)
    return rd, gather, e_rt


_BUF = {}


def readout(w1, s1, bm, backend):
    """Identity readout of one expert: w1 (K/2, N) uint8 view with stride(-2) == 1, s1 (K/32, N) uint8 view.
    Returns the (K, N) bf16 output as the kernel computed it and the config it used."""
    K, N = w1.shape[0] * 2, w1.shape[1]
    rd, gather, e_rt = route_all_to_expert0(K, bm)
    key = (e_rt, K, N)
    if key not in _BUF:
        _BUF.clear()
        torch.cuda.empty_cache()
        _BUF[key] = (torch.zeros(e_rt, N, K // 2, dtype=torch.uint8, device=DEV),
                     torch.full((e_rt, N, K // 32), 127, dtype=torch.uint8, device=DEV),
                     torch.eye(K, device=DEV, dtype=torch.bfloat16))
    wb, sb, x = _BUF[key]
    wb[0].copy_(w1.transpose(0, 1))
    sb[0].copy_(s1.transpose(0, 1))
    n_seen = len(_SEEN_CFG)
    y = moe_gemm_a16w4(x, wb.transpose(1, 2), None, sb.transpose(1, 2), None, None, None, rd, gather_indx=gather,
                       gammas=None, swizzle_mx_scale=None, apply_swiglu=False, backend=backend)
    torch.cuda.synchronize()
    out = torch.empty_like(y)
    out[gather.long()] = y
    cfg = _SEEN_CFG[n_seen] if (backend is None and len(_SEEN_CFG) > n_seen) else {"kernel": "triton"}
    return out, cfg


# ----------------------------------------------------------------------------------------------------------------
# T1: exhaustive (fp4 code x e8m0) domain on every serving K / block_m / block_n
# ----------------------------------------------------------------------------------------------------------------
def t1(seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    rows, summary = [], {}
    for K in (HIDDEN, 640, 1152):
        for N in (256, 1024):  # 256: one column per e8m0 value; at K=640/1152 bm16 also takes the block_n=64 branch
            w = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device=DEV, generator=g)
            s_col = (torch.arange(N, device=DEV) % 256).to(torch.uint8)
            s = s_col.view(N, 1).expand(N, K // 32).contiguous()
            s_rand = torch.randint(3, 223, (N, K // 32), dtype=torch.uint8, device=DEV, generator=g)
            # patch-004 padding pattern (vLLM create_weights zero-fill: fp4 byte 0, e8m0 0): even columns are whole
            # padded gate-up output columns; odd columns carry random in-range data in their first K - K/4 rows and
            # padded down-proj K rows (zero bytes, e8m0 0) after it
            w_pad, s_pad = w.clone(), s_rand.clone()
            w_pad[0::2], s_pad[0::2] = 0, 0
            kq = (K // 32) // 4
            w_pad[1::2, (K // 2) - kq * 16:], s_pad[1::2, (K // 32) - kq:] = 0, 0
            for bm in BMS:
                for scales_name, wv, sc in (("per_column_0_255", w, s), ("random_3_222", w, s_rand),
                                            ("padding_pattern", w_pad, s_pad)):
                    w1, s1 = wv.transpose(0, 1), sc.transpose(0, 1)
                    ref = dequant_exact(w1.unsqueeze(0), s1.unsqueeze(0))[0].to(torch.bfloat16)
                    for backend in (None, "triton"):
                        got, cfg = readout(w1, s1, bm, backend)
                        bad = bitwise_mismatch(got, ref)
                        zsign = ((got == 0) & (ref == 0) & (bits(got) != bits(ref))).sum().item()
                        sval = s1.unsqueeze(0)  # (1, K/32, N)
                        sc_k = sval[0].repeat_interleave(32, dim=0)  # (K, N)
                        in_range = (sc_k >= 3) & (sc_k <= 222)
                        row = dict(test="T1", K=K, N=N, bm=bm, scales=scales_name,
                                   backend=backend or "shipped(None)", cfg=cfg,
                                   elems=K * N, elems_in_range=int(in_range.sum()),
                                   mismatch_in_range=int((bad & in_range).sum()),
                                   mismatch_out_of_range=int((bad & ~in_range).sum()),
                                   zero_sign_diffs=zsign)
                        if scales_name == "padding_pattern":
                            padm = sc_k == 0
                            row["padded_elems"] = int(padm.sum())
                            row["padded_nonzero"] = int((padm & (got != 0)).sum())  # NaN counts as non-zero
                        if scales_name == "per_column_0_255":
                            # per e8m0 value: exact for all codes? zeros (codes 0, 8) exactly zero?
                            codes = torch.stack([(w1 & 0xF), (w1 >> 4)], dim=1).reshape(K, N)
                            zero_code = (codes == 0) | (codes == 8)
                            per_s = {}
                            for v in range(256):
                                cols = (s_col == v)
                                if not cols.any():
                                    continue
                                b = bad[:, cols]
                                z = zero_code[:, cols]
                                per_s[v] = dict(all_codes_exact=bool(b.sum() == 0),
                                                zero_codes_exact=bool(b[z].sum() == 0),
                                                bad_codes=sorted({int(c) for c in codes[:, cols][b].unique().tolist()}))
                            row["exact_e8m0_values"] = [v for v, d in per_s.items() if d["all_codes_exact"]]
                            row["zero_codes_exact_e8m0_values"] = [v for v, d in per_s.items() if d["zero_codes_exact"]]
                            row["inexact_e8m0_bad_codes"] = {v: d["bad_codes"] for v, d in per_s.items() if not d["all_codes_exact"]}
                        rows.append(row)
                        print(json.dumps({k: v for k, v in row.items() if k not in ("exact_e8m0_values", "zero_codes_exact_e8m0_values", "inexact_e8m0_bad_codes")}), flush=True)
    # summary over the shipped kernel
    shipped = [r for r in rows if r["backend"] != "triton"]
    summary["shipped_mismatch_in_range"] = sum(r["mismatch_in_range"] for r in shipped)
    summary["shipped_elems_in_range"] = sum(r["elems_in_range"] for r in shipped)
    pc = [r for r in shipped if r["scales"] == "per_column_0_255"]
    ex = set(range(256))
    zx = set(range(256))
    for r in pc:
        ex &= set(r["exact_e8m0_values"])
        zx &= set(r["zero_codes_exact_e8m0_values"])
    summary["shipped_exact_for_all_codes_e8m0"] = _ranges(sorted(ex))
    summary["shipped_zero_codes_exact_e8m0"] = _ranges(sorted(zx))
    tr = [r for r in rows if r["backend"] == "triton" and r["scales"] == "per_column_0_255"]
    ex_t = set(range(256))
    for r in tr:
        ex_t &= set(r["exact_e8m0_values"])
    summary["stock_triton_exact_for_all_codes_e8m0"] = _ranges(sorted(ex_t))
    pp = [r for r in shipped if r["scales"] == "padding_pattern"]
    summary["shipped_padding_pattern"] = dict(readouts=len(pp), padded_elems=sum(r["padded_elems"] for r in pp),
                                              padded_nonzero=sum(r["padded_nonzero"] for r in pp),
                                              data_mismatch=sum(r["mismatch_in_range"] for r in pp))
    summary["note_per_column"] = ("per_column_0_255 puts one e8m0 value in a whole column; an e8m0 value whose "
                                  "non-zero codes decode to inf/NaN turns the whole column NaN in the identity "
                                  "readout (0 * inf), so zero codes at such values are tested by padding_pattern")
    summary["configs_exercised"] = sorted({json.dumps(r["cfg"], sort_keys=True) for r in shipped})
    return rows, summary


def _ranges(vals):
    out, start = [], None
    for i, v in enumerate(vals):
        if start is None:
            start = v
        if i + 1 == len(vals) or vals[i + 1] != v + 1:
            out.append(f"{start}..{v}" if v != start else f"{v}")
            start = None
    return out


# ----------------------------------------------------------------------------------------------------------------
# checkpoint loading in vLLM's layout
# ----------------------------------------------------------------------------------------------------------------
class Ckpt:
    def __init__(self, path):
        from safetensors import safe_open
        self.path = path
        self.map = json.load(open(os.path.join(path, "model.safetensors.index.json")))["weight_map"]
        self._open, self._files = safe_open, {}

    def get(self, name):
        f = self.map[name]
        if f not in self._files:
            self._files[f] = self._open(os.path.join(self.path, f), framework="pt", device="cpu")
        t = self._files[f].get_tensor(name)
        return t.view(torch.uint8)

    def n_experts(self, prefix):
        return len({k.split(".")[-3] for k in self.map if k.startswith(prefix + ".ffn.experts.") and k.endswith("w1.weight")})

    def expert(self, prefix, e):
        p = f"{prefix}.ffn.experts.{e}."
        return {k: self.get(p + k).to(DEV) for k in ("w1.weight", "w1.scale", "w3.weight", "w3.scale", "w2.weight", "w2.scale")}


def vllm_tensors(ex, layout, rank):
    """One expert's kernel inputs as vLLM builds them on gfx942 for this TP slice: zero-filled buffers of the padded
    size (create_weights: torch.zeros), the checkpoint slice copied in, gate/up interleaved (oracle/mxfp4.py
    interleave_gate_up), StridedLayout (no byte rewrite). Returns ((w13, s13), (w2, s2)) as (K/2, N) / (K/32, N) views
    with stride(-2) == 1, plus the unpadded intermediate size."""
    _, I, Ip = LAYOUTS[layout]
    r0, r1 = rank * I, (rank + 1) * I
    w13 = torch.zeros(2 * Ip, HIDDEN // 2, dtype=torch.uint8, device=DEV)
    s13 = torch.zeros(2 * Ip, HIDDEN // 32, dtype=torch.uint8, device=DEV)
    w13[:I], s13[:I] = ex["w1.weight"][r0:r1], ex["w1.scale"][r0:r1]
    w13[Ip:Ip + I], s13[Ip:Ip + I] = ex["w3.weight"][r0:r1], ex["w3.scale"][r0:r1]

    def interleave(t):
        gate, up = t.chunk(2, dim=0)
        return torch.stack((gate, up), dim=1).reshape(t.shape)

    w13, s13 = interleave(w13), interleave(s13)
    w2 = torch.zeros(HIDDEN, Ip // 2, dtype=torch.uint8, device=DEV)
    s2 = torch.zeros(HIDDEN, Ip // 32, dtype=torch.uint8, device=DEV)
    w2[:, :I // 2] = ex["w2.weight"][:, r0 // 2:r1 // 2]
    s2[:, :I // 32] = ex["w2.scale"][:, r0 // 32:r1 // 32]
    return (w13.transpose(0, 1), s13.transpose(0, 1)), (w2.transpose(0, 1), s2.transpose(0, 1)), I


# ----------------------------------------------------------------------------------------------------------------
# T2: real checkpoint identity readout
# ----------------------------------------------------------------------------------------------------------------
def t2(ck, prefixes, experts, bms):
    agg = dict(readouts=0, elems=0, mismatches=0, padded_elems=0, padded_nonzero=0, zero_sign_diffs=0, cfgs=set())
    per_prefix = {}
    t0 = time.time()
    for prefix in prefixes:
        pp = dict(readouts=0, elems=0, mismatches=0, padded_elems=0, padded_nonzero=0, experts=0)
        n_e = ck.n_experts(prefix)
        for e in (range(n_e) if experts is None else range(min(experts, n_e))):
            pp["experts"] += 1
            ex = ck.expert(prefix, e)
            for layout, (ranks, I, Ip) in LAYOUTS.items():
                for rank in range(ranks):
                    (w13, s13), (w2, s2), _ = vllm_tensors(ex, layout, rank)
                    for proj, (w1, s1) in (("gateup", (w13, s13)), ("down", (w2, s2))):
                        ref = dequant_exact(w1.unsqueeze(0), s1.unsqueeze(0))[0].to(torch.bfloat16)
                        K, N = ref.shape
                        if proj == "gateup":   # padded output columns: interleaved index n -> row n // 2 of its half
                            pad = torch.zeros(K, N, dtype=torch.bool, device=DEV)
                            pad[:, 2 * I:] = True
                        else:                  # padded K rows
                            pad = torch.zeros(K, N, dtype=torch.bool, device=DEV)
                            pad[I:, :] = True
                        for bm in bms:
                            got, cfg = readout(w1, s1, bm, None)
                            bad = bitwise_mismatch(got, ref)
                            nm = int(bad.sum())
                            pad_nz = int((pad & (got != 0)).sum())   # NaN != 0 is True, so NaN counts as non-zero
                            zs = int(((got == 0) & (ref == 0) & (bits(got) != bits(ref))).sum())
                            for d in (agg, pp):
                                d["readouts"] += 1
                                d["elems"] += K * N
                                d["mismatches"] += nm
                                d["padded_elems"] += int(pad.sum())
                                d["padded_nonzero"] += pad_nz
                            agg["zero_sign_diffs"] += zs
                            agg["cfgs"].add(json.dumps(cfg, sort_keys=True))
                            if nm or pad_nz:
                                print(f"T2 MISMATCH {prefix} e{e} {layout} r{rank} {proj} bm{bm}: {nm} mismatches, {pad_nz} non-zero padded", flush=True)
            if e % 32 == 0:
                print(f"T2 {prefix} expert {e}: {pp} ({time.time() - t0:.0f} s)", flush=True)
        per_prefix[prefix] = pp
        print(f"T2 {prefix} done: {pp}", flush=True)
    agg["cfgs"] = sorted(agg["cfgs"])
    agg["per_prefix"] = per_prefix
    agg["seconds"] = round(time.time() - t0, 1)
    return agg


# ----------------------------------------------------------------------------------------------------------------
# T3: end-to-end MoE block, real weights, serving token counts
# ----------------------------------------------------------------------------------------------------------------
def t3(ck, prefix, layout, rank, token_counts, seed):
    _, I, Ip = LAYOUTS[layout]
    pads = sorted({Ip, int(math.ceil(I / 256) * 256)})  # shipped (patch 004) and stock vLLM 256-alignment
    n_e = ck.n_experts(prefix)
    exs = [ck.expert(prefix, e) for e in range(n_e)]
    stacks = {}
    for P in pads:
        LAYOUTS["_tmp"] = (LAYOUTS[layout][0], I, P)
        t = [vllm_tensors(ex, "_tmp", rank) for ex in exs]
        # (E, N, K/2) contiguous, then the (E, K/2, N) view with stride(-2) == 1 that vLLM hands the kernel
        st = lambda i, j: torch.stack([a[i][j].transpose(0, 1) for a in t]).transpose(1, 2)
        stacks[P] = (st(0, 0), st(0, 1), st(1, 0), st(1, 1))
        assert stacks[P][0].stride(-2) == 1 and stacks[P][2].stride(-2) == 1
        del t
    LAYOUTS.pop("_tmp")
    del exs
    # oracle weights: exact dequant of the unpadded slice (per expert, to bound peak memory)
    w13u = torch.stack([dequant_exact(stacks[Ip][0][e:e + 1], stacks[Ip][1][e:e + 1])[0, :, :2 * I].to(torch.bfloat16)
                        for e in range(n_e)])
    w2u = torch.stack([dequant_exact(stacks[Ip][2][e:e + 1], stacks[Ip][3][e:e + 1])[0, :I, :].to(torch.bfloat16)
                       for e in range(n_e)])
    g = torch.Generator(device=DEV).manual_seed(seed)
    rows = []
    for T in token_counts:
        x = torch.randn(T, HIDDEN, device=DEV, generator=g).to(torch.bfloat16)
        logits = torch.randn(T, n_e, device=DEV, generator=g)
        rd, gather, scatter = routing(logits, TOPK, sm_first=False)
        # oracle: fp32 matmuls on exact bf16 weights, bf16 intermediate (as the kernel stores it)
        h_ref = moe_gemm_torch(x, w13u, None, rd, gather_indx=gather, apply_swiglu=True, alpha=1.0,
                               limit=SWIGLU_LIMIT, add_residual=False).to(torch.bfloat16)
        y_ref = moe_gemm_torch(h_ref, w2u, None, rd, scatter_indx=scatter, gammas=rd.gate_scal).float()
        outs = {}
        for P in pads:
            w13, s13, w2, s2 = stacks[P]
            for backend in (None, "triton"):
                h = moe_gemm_a16w4(x, w13, None, s13, None, None, None, rd, gather_indx=gather, gammas=None,
                                   swizzle_mx_scale=None, apply_swiglu=True, alpha=1.0, limit=SWIGLU_LIMIT,
                                   swiglu_add_residual=False, backend=backend)
                pad_cols_nz = int((h[:, I:] != 0).sum())
                y = moe_gemm_a16w4(h, w2, None, s2, None, None, None, rd, scatter_indx=scatter,
                                   gammas=rd.gate_scal, swizzle_mx_scale=None, backend=backend)
                torch.cuda.synchronize()
                d = y.float() - y_ref
                name = f"{'shipped' if backend is None else 'triton'}_pad{P}"
                outs[name] = y
                h_d = h[:, :I].float() - h_ref.float()
                rows.append(dict(test="T3", prefix=prefix, n_experts=n_e, layout=layout, rank=rank, tokens=T, block_m=rd.block_m,
                                 variant=name, rel_err=(d.norm() / y_ref.norm()).item(), max_abs=d.abs().max().item(),
                                 ref_absmax=y_ref.abs().max().item(), gateup_rel_err=(h_d.norm() / h_ref.float().norm()).item(),
                                 padded_intermediate_nonzero=pad_cols_nz, nan=int(torch.isnan(y).sum())))
                print(json.dumps(rows[-1]), flush=True)
        base = outs[f"shipped_pad{Ip}"]
        for name, y in outs.items():
            rows.append(dict(test="T3-agree", prefix=prefix, layout=layout, tokens=T, a=f"shipped_pad{Ip}", b=name,
                             bitwise_equal_frac=(bits(y) == bits(base)).float().mean().item(),
                             rel_diff=((y.float() - base.float()).norm() / base.float().norm()).item()))
            print(json.dumps(rows[-1]), flush=True)
    return rows


def provenance():
    import aiter
    root = os.path.dirname(aiter.__file__)
    files = ["ops/triton/moe/moe_op_gemm_a16w4.py", "ops/triton/_gluon_kernels/gfx942/moe/moe_op_gemm_a16w4.py"]
    import vllm
    vf = os.path.join(os.path.dirname(vllm.__file__), "model_executor/layers/fused_moe/oracle/mxfp4.py")
    out = {f"aiter/{f}": hashlib.sha256(open(os.path.join(root, f), "rb").read()).hexdigest() for f in files}
    out["vllm/model_executor/layers/fused_moe/oracle/mxfp4.py"] = hashlib.sha256(open(vf, "rb").read()).hexdigest()
    out["gpu"] = torch.cuda.get_device_name(0)
    out["torch"], out["triton"] = torch.__version__, triton.__version__
    out["image"] = os.environ.get("IMAGE", "")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tests", default="t1,t2,t3")
    ap.add_argument("--layers", default="0,39")
    ap.add_argument("--mtp", default="0")
    ap.add_argument("--t2-experts", default="all", help="'all' or a count (first N experts)")
    ap.add_argument("--t2-bms", default="16,32,64,128")
    ap.add_argument("--t3-tokens", default="16,96,1152,4096,8192")
    ap.add_argument("--t3-prefixes", default="layers.0,layers.39,mtp.0")
    ap.add_argument("--seed", type=int, default=201)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tests = set(args.tests.split(","))
    res = {"provenance": provenance(), "args": vars(args)}
    print(json.dumps(res["provenance"]), flush=True)
    if "t1" in tests:
        rows, summ = t1(args.seed)
        res["t1_summary"], res["t1_rows"] = summ, rows
        print("T1 SUMMARY", json.dumps(summ), flush=True)
    ck = Ckpt(args.model)
    if args.layers == "all":  # every prefix that has routed experts in the checkpoint
        prefixes = sorted({k.split(".ffn.experts.")[0] for k in ck.map if ".ffn.experts." in k},
                          key=lambda p: (p.startswith("mtp"), int(p.split(".")[1])))
    else:
        prefixes = [f"layers.{l}" for l in args.layers.split(",") if l] + [f"mtp.{m}" for m in args.mtp.split(",") if m]
    print("prefixes:", prefixes, flush=True)
    if "t2" in tests:
        experts = None if args.t2_experts == "all" else int(args.t2_experts)
        res["t2"] = t2(ck, prefixes, experts, [int(b) for b in args.t2_bms.split(",")])
        print("T2 SUMMARY", json.dumps({k: v for k, v in res["t2"].items() if k != "cfgs"}), flush=True)
    if "t3" in tests:
        res["t3_rows"] = []
        toks = [int(t) for t in args.t3_tokens.split(",")]
        for prefix in args.t3_prefixes.split(","):
            for layout in LAYOUTS:
                res["t3_rows"] += t3(ck, prefix, layout, 0, toks, args.seed)
                torch.cuda.empty_cache()
    with open(os.path.join(args.out, "parity_issue201.json"), "w") as f:
        json.dump(res, f, indent=1, default=str)
    print("wrote", os.path.join(args.out, "parity_issue201.json"))


if __name__ == "__main__":
    main()
