#!/usr/bin/env python3
"""Histogram of the e8m0 block scales of every routed-expert weight (w1/w2/w3 .scale) in a DeepSeek-V4.1-Flash snapshot,
read straight from the safetensors bytes (no torch). Evidence for mlcommons/endpoints_submissions#201: the gfx942 Gluon
dequant is bit-exact for e8m0 2..223 (documented 3..222).
    python3 e8m0_scale_scan.py <snapshot dir> <out dir>
"""
import json, struct, sys, glob, os, collections, numpy as np
M = sys.argv[1]
hist = {"layers": np.zeros(256, np.int64), "mtp": np.zeros(256, np.int64)}
per_w = collections.defaultdict(lambda: np.zeros(256, np.int64))
dtypes = collections.Counter(); ntens = collections.Counter()
for f in sorted(glob.glob(os.path.join(M, "*.safetensors"))):
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]; hdr = json.loads(fh.read(n)); base = 8 + n
        for k, v in hdr.items():
            if k == "__metadata__" or ".experts." not in k or not k.endswith(".scale"): continue
            dtypes[v["dtype"]] += 1
            s, e = v["data_offsets"]; fh.seek(base + s); b = np.frombuffer(fh.read(e - s), np.uint8)
            grp = "mtp" if k.startswith("mtp.") else "layers"
            h = np.bincount(b, minlength=256); hist[grp] += h; per_w[(grp, k.split(".")[-2])] += h; ntens[grp] += 1
print("scale dtypes:", dict(dtypes)); print("tensors:", dict(ntens))
for g, h in hist.items():
    nz = np.nonzero(h)[0]
    print(f"{g}: values={h.sum():,} min_code={nz.min()} max_code={nz.max()} below3={h[:3].sum()} above222={h[223:].sum()} code255(NaN)={h[255]}")
for (g, w), h in sorted(per_w.items()):
    nz = np.nonzero(h)[0]; print(f"  {g} {w}: min={nz.min()} max={nz.max()} n={h.sum():,}")
np.save(os.path.join(sys.argv[2], "e8m0_hist_layers.npy"), hist["layers"]); np.save(os.path.join(sys.argv[2], "e8m0_hist_mtp.npy"), hist["mtp"])
