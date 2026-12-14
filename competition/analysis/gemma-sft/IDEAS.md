# Ranked ideas for gemma4-26b-a4b-sft-ep2 (section 5)

From the map (NIGHT_LOG section 3) and the step table (STEP_TABLE.md). Points that fit on 2x B200 at base:
1k, 2k, 4k and 8k, each at batch 1 and at max batch. 16k and 32k are not measured on B200; the row's notes give
225 GiB at 16k on B300, above B200's 183 GiB.

The rank is expected e2e gain x probability / cost. "S" means the code is in a sensitive path: never built
tonight, listed in IDEAS_DEFERRED.md.

| rank | ID | idea | step | expected gain per point | expected e2e gain | probability | cost | free diagnostic first? |
|---|---|---|---|---|---|---|---|---|
| deferred | C1 | Chunked matmul attention for causal global layers past the matmul budget | 5 | measured: 8192x1 1.38, 4096x2 1.17-1.19; 2048x1 unchanged | about +15% if the batch-max points follow | - | built, gated, screened twice | not kept: the step-1 grad norm differs (chaotic at this point, see IDEAS_DEFERRED.md); needs Suraj's decision |
| dropped | F1 | Remove the 25 per-step host syncs of the compiled `flex_attention` guard | 4 | none: the probe (probe-guard) shows the guard is `___as_tensor(L['scale']).item() == 1.0`, a CPU tensor made from the Python float `scale`, so it is no GPU sync | 0 | - | - | done |
| 3 | O1 | Cache AdamWBF16's launch tables across steps (only the step and lr change) | 15 | 1k, 2k: -0.5% to -2% (host time at the step end, partly hidden) | under +1% | 0.3 | about 40 lines in `halo/optimizers/adamw_bf16.py` (not S) | yes: the host time of `_launch_tables` in a plain run |
| 4 | R1 | Fuse Gemma 4's post-norm with its residual add (one launch instead of two) | 6 | 1k, 2k: -1% to -2%; 8k: -1% | about +1% | 0.3 | Liger wrapper `fused_modules.py` (not S); a new kernel or Liger's fused add-norm | yes: count the norm and add launches per layer |
| 5 | C2 | With C1, check whether 16384x1 now fits | 5 | a new point fits (it counts as listed, not as a speedup) | listed | 0.2 | a probe launch (about $1.5) | yes: a memory estimate from the 8k peak |
| - | L1 | Liger cross-entropy's 3 host syncs | 11 | 1k, 2k: -1% | small | 0.2 | Liger is a dependency; Halo's wrapper can only pass what Liger reads | yes: read Liger's forward for what it `.item()`s |

Checked against history:
- C1 is not the matmul path's budget raised: the budget exists for saved-score memory, and C1 saves no scores. It
  is not a "did not help" lever (no low precision, no compile, no DeepGEMM).
- F1, O1 and R1 are host and launch work, which agent-docs/optimization/README.md does not list as tried.
