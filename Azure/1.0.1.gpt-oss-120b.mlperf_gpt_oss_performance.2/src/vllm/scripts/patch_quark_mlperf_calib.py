"""Make a copy of Quark's quantize_quark.py that calibrates on the MLPerf set.

MLPerf Endpoints v1.0 (endpoints_rules.md §2.9.3) only permits PTQ that uses
the published calibration set. Quark's example script only offers public text
datasets (pileval, wikitext, ...), so this swaps its calibration dataloader for
one that reads the pre-tokenized prompts (`input_tokens`) from the MLPerf
gpt-oss-120b calibration parquet named by $MLPERF_CALIB_PARQUET.

Usage: python3 patch_quark_mlperf_calib.py <quantize_quark.py> <output.py>
"""

import sys

LOADER = '''

def _mlperf_calib_dataloader(dataset_name, tokenizer, batch_size, num_calib_data, seqlen, device):
    """Calibration batches from the MLPerf calibration parquet.

    One unpadded, untruncated prompt per batch (batch_size=1), so dataset_name,
    tokenizer, batch_size and seqlen are ignored. num_calib_data > 0 takes the
    first N prompts; otherwise all of them are used.
    """
    import os

    import pyarrow.parquet as pq
    import torch
    from torch.utils.data import DataLoader

    path = os.environ["MLPERF_CALIB_PARQUET"]
    prompts = pq.read_table(path, columns=["input_tokens"]).column("input_tokens").to_pylist()
    if num_calib_data and num_calib_data > 0:
        prompts = prompts[:num_calib_data]
    lengths = [len(p) for p in prompts]
    print(
        f"[INFO]: MLPerf calibration set {path}: {len(prompts)} prompts, "
        f"{sum(lengths)} tokens (min {min(lengths)}, max {max(lengths)})"
    )
    samples = [torch.tensor(p, dtype=torch.long, device=device) for p in prompts]
    return DataLoader(samples, batch_size=1, shuffle=False)

'''

CALL = "calib_dataloader = get_calib_dataloader("


def main() -> None:
    src, dst = sys.argv[1], sys.argv[2]
    code = open(src).read()
    if code.count(CALL) != 1:
        sys.exit(f"Expected exactly one '{CALL}' in {src}; Quark version changed?")
    code = code.replace(CALL, "calib_dataloader = _mlperf_calib_dataloader(")
    first_def = code.index("\ndef ")
    code = code[:first_def] + LOADER + code[first_def:]
    with open(dst, "w") as f:
        f.write(code)
    print(f"Wrote {dst}")


if __name__ == "__main__":
    main()
