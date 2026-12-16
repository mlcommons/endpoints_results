#!/usr/bin/env python3
"""Checks that a DeepSeek-R1 folder holds exactly deepseek-ai/DeepSeek-R1 at the revision our results used.

Every file of that revision (as the Hugging Face API lists it) must be present with the same size and the same
content: sha256 for the weight files (Git LFS), the git blob hash for the small ones (config, tokenizer, code).
Files hash in parallel, so the 642 GB take a few minutes on local NVMe. Extra files in the folder are listed but
are not errors (vLLM reads only the model's own files). Needs internet access to huggingface.co, no token.

Usage: python3 scripts/model_check.py /path/to/DeepSeek-R1 [result.json]
"""
import hashlib
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO, REVISION = "deepseek-ai/DeepSeek-R1", "56d4cbbb4d29f4355bab4b9a39ccb717a14ad5ad"


def file_list():
    url = f"https://huggingface.co/api/models/{REPO}/tree/{REVISION}?recursive=1"
    with urllib.request.urlopen(url, timeout=60) as r:
        return [f for f in json.load(r) if f["type"] == "file"]


def digest(job):
    path, kind = job
    h = hashlib.sha256() if kind == "sha256" else hashlib.sha1()
    if kind == "git":   # git blob hash: sha1 of "blob <size>\0" + content
        h.update(b"blob %d\0" % os.stat(path).st_size)
    with open(path, "rb") as f:
        while True:
            chunk = f.read(16 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def main():
    root = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    t0 = time.time()
    res = {"repo": REPO, "revision": REVISION, "folder": str(root.resolve()), "files": 0, "matching": 0,
           "by_sha256": 0, "by_git_hash": 0, "missing": [], "size_differs": [], "content_differs": [], "extra_files": []}
    try:
        files = file_list()
    except Exception as e:   # no internet: nothing to compare against
        res["error"] = f"could not read the file list from Hugging Face: {e}"
        files = []
    res["files"] = len(files)
    jobs = []
    for f in files:
        p = root / f["path"]
        if not p.is_file():
            res["missing"].append(f["path"])
        elif p.stat().st_size != f["size"]:
            res["size_differs"].append(f["path"])
        else:
            lfs = f.get("lfs")
            jobs.append((f["path"], str(p), "sha256" if lfs else "git", lfs["oid"] if lfs else f["oid"]))
    with ProcessPoolExecutor(min(16, os.cpu_count() or 4)) as ex:
        for (name, _, kind, want), got in zip(jobs, ex.map(digest, [(p, k) for _, p, k, _ in jobs])):
            if got == want:
                res["matching"] += 1
                res["by_sha256" if kind == "sha256" else "by_git_hash"] += 1
            else:
                res["content_differs"].append(name)
    listed = {f["path"] for f in files}
    if root.is_dir():
        res["extra_files"] = sorted(str(p.relative_to(root)) for p in root.rglob("*")
                                    if p.is_file() and ".cache" not in p.parts and str(p.relative_to(root)) not in listed)[:200]
    res["match"] = bool(files) and res["matching"] == len(files)
    res["seconds"] = round(time.time() - t0)
    if out:
        out.write_text(json.dumps(res, indent=1))
    print(f"{root}: {res['matching']} of {res['files']} files match {REPO}@{REVISION[:8]} "
          f"({res['by_sha256']} by sha256, {res['by_git_hash']} by git hash) in {res['seconds']} s")
    for k in ("missing", "size_differs", "content_differs"):
        if res[k]:
            print(f"  {k.replace('_', ' ')}: {', '.join(res[k][:20])}")
    if res["extra_files"]:
        print(f"  extra files (not used by vLLM): {len(res['extra_files'])}, e.g. {', '.join(res['extra_files'][:5])}")
    if res.get("error"):
        print(f"  {res['error']}")
    sys.exit(0 if res["match"] else 1)


if __name__ == "__main__":
    main()
