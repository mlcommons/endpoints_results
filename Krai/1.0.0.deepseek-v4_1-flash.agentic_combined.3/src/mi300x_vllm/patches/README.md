# Kernel / code patch tracking

Tracked changes to the pinned vLLM ROCm image. Dev runs apply patches as read-only
bind-mount overlays (no image rebuild, no `docker commit`); the submission freezes the
KEPT set into a Dockerfile built `FROM` the pinned digest and ships this directory in
`shared/src/` (MLPerf disclosure — see `MLperf_Endpoints_Data/submission/requirements.md`:
custom kernels must be public by submission time, open vLLM PRs count).

## Baseline

```
image:  vllm/vllm-openai-rocm:nightly-rocm100-5555a2d8f7116b2b4877f66516f4128176cf722a
digest: vllm/vllm-openai-rocm@sha256:e7d4d8643501172acc5e9a6fcc3739680359613c2904ec977cde9e721e798e82
```

Re-baseline the whole patch stack if this ever changes.

## Layout

```
patches/
  MANIFEST            # ordered list of KEPT patch ids — the current accepted stack
  README.md           # this file
  _template/          # copy to start a new patch
  NNN-<slug>/
    META.yaml         # what/why, microbench delta, verdict, upstream PR, dates
    patch.diff        # git diff vs the image's original file(s) — for review + upstreaming
    files/            # full replacement files, mirroring the container path:
                      #   files/usr/local/lib/python3.12/dist-packages/vllm/.../kernel.py
                      #   (tuned-config drops, e.g. fused_moe/configs/*.json, go here too)
```

`files/` is what gets mounted; `patch.diff` is the reviewable record. Keep them in sync:
regenerate the diff with `diff -u <original-from-container> files/<path>` after any edit.

## Workflow

1. `cp -r patches/_template patches/NNN-<slug>` (next free number), fill `META.yaml`,
   put the replacement file(s) under `files/`, write `patch.diff`.
2. Test as a candidate: `scripts/fast_bench.sh <tag> --patch NNN-<slug>` — the KEPT stack
   from `MANIFEST` is applied automatically; `--patch` adds the candidate on top.
   (`--no-patches` runs the bare image, e.g. for re-baselining.)
3. KEEP → append the id to `MANIFEST` and set `verdict: KEPT` in META.
   REVERT → set `verdict: REVERTED` and leave the dir in place (history).
4. Every run's `server_configs/provenance.txt` records the image digest, the effective
   patch list, and the workspace git SHA — results stay traceable.
5. Before the submission sweep: open upstream PRs for every KEPT code patch (record the
   URL in META), build the frozen image from a Dockerfile applying `MANIFEST` in order,
   and run the sweep on that image — **bind-mount overlays are for dev only**.

Mount conflicts (two patches shipping the same file): later MANIFEST entry wins;
`scripts/apply_patches.sh` prints a warning — prefer merging such patches.
