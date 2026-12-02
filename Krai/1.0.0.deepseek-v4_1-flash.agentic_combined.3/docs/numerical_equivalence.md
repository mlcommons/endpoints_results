# Numerical equivalence of the MoE kernel patches (002, 004, 005, 007)

Written in review (2026-11-20) in answer to [mlcommons/endpoints_submissions#201](https://github.com/mlcommons/endpoints_submissions/issues/201).
Every measurement below was made on 2026-11-20 on the submission image itself (`krai/vllm-openai-rocm-dsv41:frozen-20261023-c1fd5fa09d8f`,
image ID `sha256:5ab290f2d59835b4d76341207977f7e12ee0cdaea0a2705a3ab7fc611a667cf8`). No overlays were used and nothing was mounted
over the image's code. The test ran on one MI300X with checkpoint `dba1be0` mounted read-only. The three files under test hash inside
the image to the same SHA-256 as the patch payloads shipped in `src/mi300x_vllm/patches/` (recorded by the run in
`parity_issue201.json`, key `provenance`):

| File in the image | SHA-256 | Shipped as |
|---|---|---|
| `aiter/ops/triton/_gluon_kernels/gfx942/moe/moe_op_gemm_a16w4.py` (kernel) | `8e67ff8e7e0fc6f7766c53313a393609454ed1136a456b1788996ea58d7781e1` | 005 `files/` (supersedes 002's kernel) |
| `aiter/ops/triton/moe/moe_op_gemm_a16w4.py` (wrapper, configs, dispatch) | `df98072ec010b6228303d08a9e036f5d8f76abcff1355ee9d7c298664da4b480` | 007 `files/` (= 002's wrapper + 007's configs) |
| `vllm/model_executor/layers/fused_moe/oracle/mxfp4.py` (pad 128) | `84193c8321d2aeb97b8c157b8dd311062c351a6e101b0b0d303445f7e94b4994` | 004 `files/` |

Scripts, logs and the full JSON results (every row, including the per-layer T2 counts) are in
`src/mi300x_vllm/evidence/issue201/`. See "Reproduce" below.

## Summary

1. **Checkpoint scales.** All 17,411,604,480 e8m0 scales of the routed-expert weights in `dba1be0` (47,232 `F8_E8M0` tensors) lie
   between 115 and 128: 117–127 in the 40 main layers and 115–128 in the three MTP modules. None is below 3 or above 222, and none
   is 255 (NaN).
2. **The dequant is exact on a domain that contains all of them.** Every fp4 code was read out through the shipped kernel at every
   e8m0 value. The output is bit-identical to `bf16(e2m1 * 2^(e8m0-127))` for all 16 codes at every e8m0 from **2 to 223**. That
   is wider than the 3..222 stated in the kernel header. It holds in all 13 launch configurations the test reached, which include
   the 12 that the served shapes use. The one exception is the sign of zero: the kernel returns −0.0 for both zero codes, where
   the reference gives +0.0 for code 0. A signed zero adds nothing to the FP32 accumulator (see below), so all comparisons treat
   ±0 as equal and count sign-of-zero differences separately.
3. **Patch 004's padding reads out as exactly zero.** vLLM fills the padding with fp4 byte 0 and e8m0 0, and e8m0 0 is outside
   that range. Those zero codes saturate to −0.0 and read out as exactly zero in every configuration. Only *non-zero* codes are
   wrong at e8m0 0, and the padding contains none.
4. **Every routed-expert weight of the checkpoint went through the shipped kernel.** That is all 40 layers × 384 experts and the
   3 MTP modules × 128 experts. Each expert was built in vLLM's exact tensor layout for every TP slice that was served (2× TP4 for
   C32–C384, 4× TP2 for C512). Each was read out at every routing block_m (16/32/64/128), for both gate-up and down. Result:
   **4,705,002,455,040 weights compared, 0 mismatches. 247,631,708,160 padded elements, all exactly 0.**
5. **The full MoE block differs from the stock kernel only by accumulation order.** The test runs gate-up + SwiGLU → down with
   real weights and routing, at 16 to 8,192 tokens, in both served layouts. Against an fp32 oracle, the shipped kernel's relative
   error is 1.649–1.677 × 10⁻³ and the stock Triton kernel's is 1.651–1.677 × 10⁻³ on the same inputs. At every point the two are
   within 0.2 % of each other, and the shipped kernel's is lower in 28 of the 60 cases. Shipped and stock outputs differ by 2.8 × 10⁻⁵ to 1.7 × 10⁻⁴ relative, and 99.35–99.996 % of output
   elements are bitwise equal. Pad 128 (patch 004) against stock vLLM's pad 256 differs by at most 6.0 × 10⁻⁵ relative. The two
   are bitwise identical in 15 of 30 cases, and every block_m 64/128 case is among them.

On (2) and (5): the dequant is exact. The only numerical difference from the stock kernel is the order of FP32 accumulation in the
K loop, which §2.9.6.2 permits. 007 changes BLOCK_K from 256 to 512 for gate-up at block_m ≤ 32, and the stock Triton kernel uses
its own tiling. 004 changes the down projection's K (640 instead of 768 at TP4; 1152 instead of 1280 at TP2). At block_m 16/32
the config table picks BLOCK_K 128 for a K that is not a multiple of 256, and 256 otherwise. That is the source of the pad-128
versus pad-256 differences. The padded weights contribute nothing (T2, T3: padded intermediate exactly 0). The statement "numerics
are unchanged" in `reviewer_notes.md` is corrected to say exactly this.

## Why e8m0 0 is safe for zero codes

The kernel turns each fp4 magnitude into a 16-bit pattern `T'[m] = bf16(m) + C` with `C = 0x3000`. It then applies the scale as one
saturating packed subtract, `v_pk_sub_i16 … clamp`, of `D = (C + 127·2^7) − e8m0·2^7`.

- `T'[0] = 0x8000` (i16 −32768), and the sign bit is ORed in, so ±0 both enter the subtract as −32768.
- Whenever `D > 0`, i.e. e8m0 ≤ 222, the result clamps to −32768 = `0x8000` = −0.0.
- For e8m0 = 0, `D = 0x6F80 > 0`, so ±0 → −0.0.
- The measured upper bound for zero codes is 223. There `D = 0`, which leaves `0x8000` unchanged.

A −0.0 weight contributes `x·(−0) = ∓0` to the FP32 accumulator. That leaves any sum with a non-zero term unchanged, and the
accumulator starts at +0. The stock Triton kernel gives +0.0 here. The 004 padding therefore contributes exactly nothing.

## T1: exhaustive (code × e8m0) domain

The test is an identity readout: X = I, so Y[k, n] = W[k, n] exactly. It goes through `moe_gemm_a16w4` with `backend=None`, which is
what vLLM passes. Weights are random bytes, so all 16 codes appear in every column. The test covers the serving K values 5120
(gate-up), 640 (TP4 down) and 1152 (TP2 down), each at N ∈ {256, 1024} and routing block_m ∈ {16, 32, 64, 128}. These
configurations engaged (block_m/block_n/block_k/warps):

- K = 5120: 16/128/512/8, 32/128/512/8, 64/128/128/8, 128/256/128/8
- K = 640: 16/64/128/4 (N = 256 only), 16/128/128/4, 32/128/128/4, 64/128/128/8, 128/256/128/8
- K = 1152: 16/128/128/4, 32/128/128/4, 64/128/128/8, 128/256/128/8

Three scale patterns were used:

| Pattern | What it checks | Shipped kernel |
|---|---|---|
| one e8m0 value per column, all 256 values | the exact domain | exact for all codes at e8m0 2..223 |
| random e8m0 3..222 per (32-K group, column) | per-group scale mapping | 0 mismatches |
| 004 padding (whole zero columns at e8m0 0; zero K rows at e8m0 0 under in-range data) | the padded region | 22,118,400 padded elements, all 0; 0 data mismatches |

Overall: 0 mismatches over 79,073,280 in-range elements. In the per-column pattern, an e8m0 value whose non-zero codes decode to
inf or NaN turns its whole column into NaN in the identity readout (0 × inf). That is why the padding pattern, not the per-column
pattern, tests zero codes at e8m0 0. On the same inputs, the stock Triton kernel is exact for e8m0 1..252.

## T2: every routed-expert weight of `dba1be0`

For each expert, vLLM's gfx942 tensors were rebuilt exactly as vLLM builds them:

- zero-filled buffers of the padded size (`create_weights`: `torch.zeros`);
- the checkpoint's TP slice copied in;
- gate and up interleaved (`interleave_gate_up`);
- StridedLayout, with no byte rewrite;
- the `(E, K/2, N)` view with stride(-2) = 1.

There were 6 slices per expert: TP4 ranks 0–3 (intermediate 576 padded to 640) and TP2 ranks 0–1 (1152, no padding needed).
Each slice was read out for gate-up and down at block_m 16/32/64/128, which gives 48 readouts per expert. Each readout was compared
bitwise against the exact dequant.

| Prefixes | Experts each | Readouts each | Elements each | Mismatches | Padded elements each | Padded ≠ 0 |
|---|---|---|---|---|---|---|
| `layers.0` … `layers.39` (40) | 384 | 18,432 | 114,756,157,440 | 0 in every layer | 6,039,797,760 | 0 in every layer |
| `mtp.0` … `mtp.2` (3) | 128 | 6,144 | 38,252,052,480 | 0 in every module | 2,013,265,920 | 0 in every module |
| **Total (43)** | **15,744** | **755,712** | **4,705,002,455,040** | **0** | **247,631,708,160** | **0** |

The per-prefix rows are in `parity_issue201.json` (`t2.per_prefix`) and in `run.log`, one `done:` line per prefix. The run took
3.4 h on one GPU. The served configurations it reached are the T1 list without 16/64/128/4, which only T1's N = 256 shape selects. There
were 262,126,515,192 sign-of-zero differences (−0.0 for code 0, see above), and no other differences.

## T3: end-to-end MoE block

T3 uses the real weights of `layers.0`, `layers.39` and `mtp.0` (rank 0 slice) in both served layouts. Activations are N(0, 1),
with random routing logits over the layer's experts and top-6 routing, as in vLLM's call: SwiGLU limit 10, no residual, and gate
weights on the down projection. The token counts 16 / 96 / 1,152 / 4,096 / 8,192 give routing block_m 16 / 16 / 32 / 64 / 128 for the
main layers (384 experts) and 16 / 16 / 64 / 128 / 128 for `mtp.0` (128 experts). The oracle is fp32 matmuls on the exactly
dequantised, *unpadded* weights, with a bf16 intermediate. The relative error is ‖y − y_ref‖ / ‖y_ref‖.

| Prefix | Layout (pad 128 / stock pad) | Shipped rel. error | Stock Triton rel. error | Shipped vs stock: rel. diff (bitwise equal) | Pad 128 vs stock pad: max rel. diff (bitwise identical) | Padded intermediate ≠ 0 | NaN |
|---|---|---|---|---|---|---|---|
| `layers.0` | TP4 (640 / 768) | 1.670–1.677e-3 | 1.671–1.677e-3 | 2.9e-5–1.1e-4 (99.90–99.996 %) | 1.8e-5 (2 of 5) | 0 | 0 |
| `layers.0` | TP2 (1152 / 1280) | 1.663–1.669e-3 | 1.663–1.669e-3 | 2.8e-5–1.4e-4 (99.86–99.996 %) | 2.8e-5 (2 of 5) | 0 | 0 |
| `layers.39` | TP4 (640 / 768) | 1.652–1.665e-3 | 1.655–1.665e-3 | 5.1e-5–1.1e-4 (99.35–99.97 %) | 1.2e-5 (3 of 5) | 0 | 0 |
| `layers.39` | TP2 (1152 / 1280) | 1.649–1.665e-3 | 1.651–1.665e-3 | 7.3e-5–9.6e-5 (99.48–99.95 %) | 2.7e-5 (2 of 5) | 0 | 0 |
| `mtp.0` | TP4 (640 / 768) | 1.666–1.667e-3 | 1.666–1.666e-3 | 3.8e-5–7.8e-5 (99.95–99.99 %) | 3.9e-5 (3 of 5) | 0 | 0 |
| `mtp.0` | TP2 (1152 / 1280) | 1.662–1.672e-3 | 1.662–1.672e-3 | 3.4e-5–1.7e-4 (99.74–99.99 %) | 6.0e-5 (3 of 5) | 0 | 0 |

How to read the columns:

- Each range covers the five token counts.
- The error columns are for the served pad. The stock-pad variant's errors differ from them by at most 2.3 × 10⁻⁷ absolute.
- In the pad column, the bracket counts the token counts at which the shipped kernel's pad-128 and stock-pad outputs are bitwise
  identical. Those are all the block_m 64/128 cases, plus `layers.39` TP4 at 16 tokens. At block_m 16/32, the config table uses
  BLOCK_K 128 for K = 640 and 1152, and 256 for K = 768 and 1280. This is an accumulation-order difference, as described above.

The gate-up output alone (bf16 intermediate) has a relative error ≤ 5.8 × 10⁻⁵ against the oracle intermediate for both kernels.
Every row is in `parity_issue201.json` (`t3_rows`).

## Reproduce

```bash
python3 src/mi300x_vllm/evidence/issue201/e8m0_scale_scan.py <dba1be0 snapshot> <out>                         # CPU, ~40 s
MODEL=<dba1be0 snapshot> src/mi300x_vllm/evidence/issue201/run_parity_issue201.sh <gpu> <out> \
    --tests t1,t2,t3 --layers all --t2-experts all                                                             # one GPU, ~3.5 h
```

`parity_issue201.py` is the exact script that produced the results. The runner copies it into the output directory before it
starts. `parity_issue201.json` holds every row, and `run.log` is the console log of the run reported here. `run.meta` records the
image ID and the arguments. `e8m0_scale_scan.out` is the output of the scale scan.

On the AITER PR: at submission time the head of ROCm/aiter#6908 (`5bcb1b634`) had `test_gfx942_gluon_dequant_codes_and_scales`.
That test ran the GEMM against the exact-dequant oracle, within tolerance, for e8m0 in 3..40, 120..134 and 200..222. Upstream
review later replaced it (`56021d62b`) with the generic `test_op` run on the Gluon path. Neither is a bitwise dequant check. The
bitwise evidence is this document.
