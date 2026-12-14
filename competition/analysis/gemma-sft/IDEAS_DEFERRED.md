# Deferred ideas (gemma4-26b-a4b-sft-ep2)

Ideas not tested tonight, each with why. None is deleted. "S" means the code is in a sensitive path
(`.github/sensitive-paths`), which needs Suraj's informed approval before any change.

## C1: chunked matmul attention for causal global layers past the matmul budget (KEPT 2026-12-08: 1.198x at 4096x2, 1.380x at 8192x1, all kit checks ok, loss over 25 steps as near fp32 as base; final head `final/sft-c1` @ d0ef9435)
- Branch `opt/sft-chunked-globals`, head 57513df8 (on base db5cca3f). It touches `halo/models/attention/sdpa_flex_sliding.py`
  (not sensitive), its tests, and agent-docs/optimization/flash-attention.md.
- Step changed: 5 (5 global layers, head_dim 512). Past `MATMUL_GLOBAL_BUDGET_BYTES` a causal call with no mask or a
  padded mask now runs query-chunked 16-bit GEMMs with fp32 logits, recomputing scores in backward, instead of SDPA's
  mem-efficient kernel (KV repeated 8x, about 45 TFLOP/s).
- Measured gain (2x B200, 2 repeats a side, two screens):
  - 8192x1: 1.384 and 1.371 (noise 1.0% / 2.6%);
  - 4096x2: 1.172 and 1.193 (noise 4.2% / 1.9%);
  - 2048x1 and 1k-4k at batch 1 take the old path (2048x1: 1.018, step-1 numbers identical).
  - Expected on the row: the same at 8192xmax and the batch-max points at 2k and 4k, which run past the budget
    (not measured: their max batch is found by the kit's probe).
- Passes:
  - every kit check (finite_loss, batch_digests, step1_loss, loss_band, loss_mean);
  - peak allocated lower at every point;
  - gate: CPU 219 (base 212), GPU 16 + 23 checks, an fp64 exact test, a left-padding test;
  - an independent review of the math and the GQA mapping.
- Why deferred:
  - **The section 6 gate's "same step-1 grad norm" fails.** At 4096x2: base 1,314-1,378 over 5 launches, head 857.2
    (deterministic). At 8192x1: 337 against 330.
  - **diag-fp32-4k2 shows the metric is chaotic here:** with the global attention in full fp32 the step-1 grad norm is
    480.5. Any change to these layers' numerics, even a more accurate one, moves it by tens of percent.
  - The step-1 loss is the steadier signal: fp32 6.82191, base 6.81892 (-0.04%), C1 6.83475 (+0.19%). C1's forward is a
    little less accurate in the model than base's, which matches the op-level probe (output error 1.25x mem-efficient
    SDPA's against fp64).
  - Peak *reserved* rises 0.9 GiB (4096x2) and 1.7-2.4 GiB (8192x1), from chunk transients of varying width.
  - Whether the gate's grad-norm item can apply to a kernel whose numerics differ, and whether a 0.19% step-1 loss
    shift is acceptable, is Suraj's decision. I did not change the rule.
- First tests, if Suraj wants it pursued:
  1. Close the accuracy gap: keep P in fp32 for the PV GEMM on chunks (or use the mem-efficient kernel's split of
     work) and recheck the step-1 loss against the fp32 reference (6.82191).
  2. Cut the reserved growth: `CHUNKED_SCORE_BYTES` at 128 MiB and the backward's dK/dV sums through `bmm_fp32(...,
     out=)`, then rescreen 4096x2 and 8192x1 (about $5).
  3. If it is kept, check whether 16384x1 now fits (C2).
- Cost so far: about $14 (gates, probes, two screens, two diagnostics).

## S1: agree the gradient-presence pattern once on text-only rows (CLOSED 2026-12-08: a small host gain cannot pass the noise at the small points; S2's 6.8 ms did not)
- Step changed: 13 (`halo/distributed/fsdp.py` `_agree_unsharded_grad_presence`, under `agreeing_post_backward`).
- Expected gain per point: 4 `cudaStreamSynchronize` per step removed. 1k and 2k (host-bound): -1% to -3%; 8k:
  about 0.
- Cost: about 30 lines; a cache keyed on the set of unsharded params that hold a gradient, invalidated when it
  changes. The risk is a hang if ranks disagree, which is the case the agreement exists for.
- Why deferred: S (`halo/distributed/**`), and a correctness risk for image rows.
- First test: count how often the agreed pattern changes over 25 steps of the row (log it under a flag in a
  profiler job); if never, measure the sync's cost at 2048x1 with a 1-repeat preview.

## S2: drop the router aux-loss coefficient lookup's model walk per step (DROPPED 2026-12-08, screen-c1s2b: +2.1% at 1024x1 and +1.1% at 2048x1, both inside noise; 1k noise 11.3%)
- Step changed: 11/12 (`halo/trainers/sft.py:227`: `base_transformers_model(model).config` walks the module tree
  through accelerate's `extract_model_from_parallel(recursive=True)`, about 3k `_recursive_unwrap` calls per step).
- Expected gain per point: 1k, 2k: -1% to -3% (11 ms of host gap per step under the profiler, perhaps 2-4 ms plain).
- Cost: about 5 lines (read the coefficient once at trainer init).
- Why deferred: S (`halo/trainers/**`).
- First test: time `base_transformers_model(model)` on the live model in a plain run; then a 1-repeat preview at
  1024x1 and 2048x1.

## S3: the gradient-checkpointing input alias runs with checkpointing off (DROPPED 2026-12-08: 6 us a forward, measured)
- Step changed: 12 (`halo/models/gradient_checkpointing.py` `_call_with_gradient_carrying_input`: 30 ms of host gap
  at 2k under the profiler, on every decoder layer's call).
- Expected gain per point: 1k, 2k: -2% to -5% if the wrapper's work can be skipped when the layer is not
  checkpointing.
- Cost: about 10 lines; the risk is cutting gradients for a frozen-input layer (the reason the patch exists).
- Why deferred: S (`halo/models/gradient_checkpointing.py`).
- First test: read whether the wrapper does anything when `self.gradient_checkpointing` is False; time it in a plain
  2k run.

## S4: fused gradient norm at HBM bandwidth (CLOSED 2026-12-08: a small host gain cannot pass the noise at the small points; S2's 6.8 ms did not)
- Step changed: 14 (`halo/trainers/parallelism/grad_clipping.py`: `_foreach_norm` reads about 26 GB of gradients
  in about 13 ms, a quarter of HBM bandwidth).
- Expected gain per point: about -8 ms per step at every point: 1k -3%, 2k -3%, 8k -1%.
- Cost: a Triton multi-tensor norm (about 80 lines) or `torch._foreach_norm` with larger chunks.
- Why deferred: S (`halo/trainers/**`).
- First test: a 1-GPU micro-benchmark of `_foreach_norm` against a Triton norm on 600 bf16 tensors of the row's
  shapes.

## S5: token and efficiency metrics off the critical path (CLOSED 2026-12-08: a small host gain cannot pass the noise at the small points; S2's 6.8 ms did not)
- Step changed: 2 (`halo/trainers/metrics/token_metrics.py`: 10-15 tiny launches before each forward).
- Expected gain per point: 1k, 2k: -1%.
- Why deferred: S (`halo/trainers/**`); `enable_efficiency_metrics` is the row's config.
- First test: count the launches between the batch's H2D copy and the first embedding kernel.

## S6: overlap DeepEP dispatch with Gemma 4's dense MLP (CLOSED 2026-12-08: a small host gain cannot pass the noise at the small points; S2's 6.8 ms did not)
- Step changed: 8 (Gemma 4 runs a dense MLP beside its experts; the dispatch could run while it computes).
- Expected gain per point: up to the dispatch time: 2k about -5%, 8k about -5%.
- Cost: a large change in the EP MoE layer; ordering risk with DeepEP's barriers.
- Why deferred: S (`halo/distributed/**`, `halo/models/moe/**`), and a large change.
- First test: measure the dense MLP's time per layer against `ep.dispatch` in the trace.

## L2: logits only at labelled positions
- Step changed: 10/11 (the LM head and the softcapped loss over every position).
- Expected gain per point: proportional to the unlabelled share (not measured): perhaps -2% to -5% at every point.
- Why deferred: the change lives in `halo/trainers/sft.py` (S) and touches the loss normalizer.
- First test: measure the labelled share of the row's data per length.

## O1: cache AdamWBF16's launch tables across steps
- Step changed: 15 (`halo/optimizers/adamw_bf16.py` `_launch_tables`, not S).
- Expected gain per point: 1k, 2k: at most about 1% (a Python loop over about 600 parameters, roughly 2-3 ms of host
  time at the step's end); 4k, 8k: 0. The per-step seeds and hyperparameters change every step, so only the offset
  rows could be cached.
- Cost: about 40 lines; the cache must be invalidated when a tensor moves (a resharded parameter, a resume).
- Why deferred: the expected gain is at or under the kit's noise floor (max(1%, 4x the median deviation)), so a
  screen could not pass the keep rule. It would only pay stacked with other host-side savings.
- First test: time `_launch_tables` in a plain 1024x1 run (host clock around the call); if above 3 ms, build it.

## R1: fuse Gemma 4's post-norms with their residual adds
- Step changed: 6 (Liger RMS norm wrapper, `halo/model_loading/liger/fused_modules.py`, not S).
- Expected gain per point: about 1% at 1k and 2k, less at 8k (the norm kernels total 7.8 ms at 2k).
- Why deferred: at or under the noise floor, and a new kernel (Liger's fused add-RMSNorm has another residual
  layout).
- First test: count norm and add launches per decoder layer in the 2k trace; compare against a fused add-norm in
  a 1-GPU micro-benchmark at the row's shapes.

## L1: Liger cross-entropy's host syncs
- Step changed: 11 (Liger `cross_entropy_forward` `.item()` x2, `cross_entropy_backward` `torch.equal`).
- Expected gain per point: about 1% at 1k and 2k.
- Why deferred: the syncs are inside Liger (a dependency; pyproject.toml and uv.lock are sensitive). Halo's wrapper
  cannot remove them without reimplementing the kernel's launcher.
- First test: read whether Liger accepts a precomputed `n_non_ignore`.

## C2: does 16384x1 fit with C1?
- Step changed: 5 (memory, not time).
- Expected gain: a point that fits on head and not on base is listed; it is no speedup.
- Why deferred: needs C1 kept first, then a probe launch at 16k (about $1.5). The 8k peak is 151.6 GiB allocated;
  16k adds roughly 50 GiB of activations at this config, against 183 GiB, so it most likely still does not fit.
- First test: one `compare.py measure` at 16384x1 on the head.
