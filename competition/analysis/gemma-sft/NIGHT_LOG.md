# MORNING SUMMARY (night run 2026-12-07 23:05 UTC to 2026-12-08 01:10 UTC)

**Current best head: unchanged, the base db5cca3f. No idea was kept.**

**Money:**
- Start balance $194.22. Now about $173.03 (Dec 7 $16.52 + Dec 8 $18.10 so far, against $207.65; the last hour's
  billing may still grow a little).
- Night spend: about **$21.19 of the $40 envelope**.
- The ~$77 final-run reserve and the $10 floor are untouched. Every Modal app is stopped.

**Ideas tested:**

| ID | idea | result | decision |
|---|---|---|---|
| C1 | Chunked matmul attention for Gemma 4's 5 global layers past the matmul budget (`sdpa_flex_sliding.py`, not sensitive) | **8192x1: 1.38x and 1.37x; 4096x2: 1.17x and 1.19x** (two screens, outside noise); 2048x1 unchanged; every kit loss check ok; peak allocated lower | **Not kept: needs your decision.** The step-1 grad norm differs (4096x2: 857 vs base 1,314-1,378), and a full-fp32 reference gives 480, so that metric is chaotic here. But the step-1 loss shows C1 slightly less accurate than base (0.19% from fp32 against 0.04%). Peak reserved +0.9 to +2.4 GiB. Branch `opt/sft-chunked-globals` @ 57513df8. |
| F1 | Remove the "25 host syncs per step" in the flex-attention path | the probe showed the guard reads a CPU tensor (`scale`), so it is no GPU sync | dropped (my profile misread, corrected in section 3) |

**Map facts that matter:**
- At 8192x1 the GPU is busy 77%, and 42% of that is the global layers on SDPA's mem-efficient kernel (305 ms backward
  per profiled step). That is the one large lever.
- At 2048x1 the step is host-bound: 292 ms plain against about 210 ms of GPU work. The real host syncs are Liger
  (3), FSDP's grad-presence agreement (4) and step_guard (2).

**Deferred** (IDEAS_DEFERRED.md, each with gain, cost, reason and first test):
- C1, for your decision. The first tests are fp32 P in the PV GEMM to close the accuracy gap, and smaller chunks to
  cut the reserved growth.
- S1-S6 and L2, all in sensitive paths (`halo/trainers/**`, `halo/distributed/**`, `gradient_checkpointing.py`):
  - S1: FSDP grad-presence syncs;
  - S2: the per-step model walk for the aux-loss coefficient;
  - S3: the checkpointing wrapper running with checkpointing off;
  - S4: the grad norm at a quarter of HBM bandwidth;
  - S5: the metrics launches;
  - S6: overlapping the dispatch with the dense MLP;
  - L2: logits only at labelled positions.
- O1 and R1, under the 1% noise floor.
- L1, inside Liger.
- C2 (does 16k fit), which waits on C1.

**Next steps (your call):**
1. Decide whether a numerics-changing kernel can pass the gate on the step-1 loss within the kit's band, given that
   the step-1 grad norm is chaotic here. If yes, I would first close C1's accuracy gap (test 1 in
   IDEAS_DEFERRED.md), then rescreen.
2. Approve (or not) work in the sensitive paths. S2 and S3 are small and aimed at the host-bound small points.
3. A bug found tonight that matters beyond C1: a fully masked query row in a recompute-style attention keeps the
   dtype minimum as its log-sum-exp. Fixed in C1 and covered by a test.

---

# Gemma 4 26B-A4B SFT step time: night log

Plan: OPTIMIZATION_LOOP.md in this folder. Branch opt/sft-step, from final/e-plus-i (8ce8cb21, the final
tokenization head E+I). Base commit db5cca3f.

## 2026-12-07: section 0, the task as set up

- opt/sft-step made from final/e-plus-i at 8ce8cb21 and pushed to origin.
- **The kit is the same on every branch that matters.** the git diff of scripts/benchmarks/reference between db5cca3f
  and upstream's halo/competition is empty: upstream's competition branch (4a6c0a60, 83 commits after db5cca3f)
  changed no kit file. So db5cca3f stays a valid base, and the head needs no merge to be measured.
- **relaxed_repeats.py is not in this tree.** It came to upstream's competition branch after db5cca3f (2e91de0e,
  12fac07e, 71fadc48). It hashes no kit file and runs the kit of the checkout in the current directory, and its
  docstring allows a downloaded copy. A preview can therefore run upstream's copy from the root of either tree, with
  no merge.
- `gemma4-26b-a4b-sft-ep2` is not one of its four 2-repeat rows (the Muse Spark Open and Muse Glimmer rows). The final
  run is at the kit's floor of 3 repeats per side; `preview` runs it at 1 or 2 repeats, never as a result.
- **Deadline mismatch, for Suraj.** Upstream's 4a6c0a60 (Dec 6, #444) moves the cutoff on the competition branch to
  Dec 13, 11:59 PM PT (Dec 14, 7:59 AM UTC), with judging Dec 14-20 and winners on Dec 21. It says the Participant
  Guide and its FAQ give these dates. The plan gives Dec 10, 10:59 PM UTC. The plan's dates stand until Suraj says
  otherwise.
- **Data mismatch, for Suraj.** The row trains on UltraChat (`HuggingFaceH4/ultrachat_200k`, rows of exactly `seq`
  tokens from whole conversations), while the organizers' full run trains on the 100k FineWeb-Edu sample. Step time
  depends on the shape, not the text, so the row's speedup should carry over. Whether the organizers' full run uses
  the row's points or one shape of its own is part of open question 1.

## 2026-12-07: section 1, the ceiling and the cost

**1. Open question to the organizers** (Suraj posts it; profiling does not wait): can one opt-gemma submission hold
a step-time change and the tokenization/data-processing change, and is its e2e gain computed on the main row only or
on both parts of the full run? Answer: not yet (asked 2026-12-07).

**2-3. The full run, part by part**, at the docs' Halo rate on 2x B300, EP2, 14,980 cluster tokens/s at 2,048 tokens
(agent-docs/optimization/throughput-benchmarks.md). 103,527,061 tokens is Gemma 4's count over the 100k sample (the
ids check of 2026-12-06).

| part | time | share | e2e gain at 5% / 10% / 20% step speedup | at 5% / 10% / 20% less step time |
|---|---|---|---|---|
| data preparation (head) | ~14.5 s | 0.21% | - | - |
| training, 103.5M tokens / 14,980 tok/s | 6,911 s (1.92 h) | 99.79% | 1.0499 / 1.0998 / 1.1995 | 1.0525 / 1.1109 / 1.2493 |
| full run | 6,925.5 s | 100% | | |

- p = 0.998: the e2e gain is the step-time gain, less 0.1% or less.
- Data preparation is 0.21% at this rate, not the ~0.5% of the plan. On a slower GPU it is smaller still.
- The tokenization work's e2e is about 1.003 (Suraj's figure). For scale: cutting a ~29 s preparation to 14.5 s
  saves 14.5 s of 6,940, which is 1.002. A 5% step speedup is worth about 16 times that.

**4. How the 12 points become one gain** (judging.py, `judge_row`, `speedup`, `noise_margin`):
- The row's gain is the **geometric mean of the per-point speedups**, each point weighted the same. Only points that
  fit on both sides count. A point that only the head fits is listed but not in the mean.
- A point's speedup is the head median over the base median, at 3 or more repeats. It is exactly 1.0 when the two
  medians differ by less than the noise margin: the larger of 1% and 4 times the typical repeat deviation
  (`NOISE_MARGIN` 0.01, `NOISE_DEVIATIONS` 4).
  - So a gain under the margin at a point counts as nothing, and so does a slowdown under the margin. A slowdown
    outside the margin lowers the mean.
- Any failed check at any point fails the row: finite_loss, batch_digests, step1_loss, loss_band, loss_mean. So does
  a point that fits on the base but not on the head.
- With equal weights, the 1k x 1 and 2k x 1 points count as much as 8k x max. Their step time is likely set by work
  that does not grow with tokens: the optimizer step, FSDP2 reduce-scatter and all-gather, launches and host syncs.
  The big points are likely set by expert GEMMs and attention. The plan covers both kinds.

**Which points fit**, a linear model through the docs' two measured peaks at EP2, batch 1, on B300: 101.8 GiB at
2,048 tokens and 225.0 at 16,384. That gives 84.2 GiB plus 8.80 GiB per 1k tokens per rank. It is an estimate only:
the first paid job measures the peaks.

| tokens per rank | peak (model) | 2x B200 (~160 GiB usable) | 2x H200 (~125 GiB usable) |
|---|---|---|---|
| 1,024 | 93.0 | fits; batch max about 8 | fits; batch max about 4 |
| 2,048 | 101.8 | fits; about 4 | fits; about 2 |
| 4,096 | 119.4 | fits; about 2 | fits at batch 1 only, tight |
| 8,192 | 154.6 | fits at batch 1 only, tight | does not fit |
| 16,384 | 225.0 | does not fit | does not fit |
| 32,768 | 365.8 | does not fit | does not fit |

- On 2x B200 about 8 of the 12 points are measured, and 16k and 32k are "does not fit". A memory saving that fits 16k
  x 1 under ~160 GiB would be listed.
- On 2x H200 about 5 points fit. Screening there can use 1k and 2k at batch 1 and max, plus 4k x 1. The big point
  (8k) needs the B200.

**5. Cost of the final run** (2x B200, all 12 points, 3 repeats, kit floor):
- **Launches.** 72 measured (12 points x 3 x 2 sides): about 48 that fit and 24 that run out of memory. Up to 20
  largest-batch probes: about 6 + 6 + 4 + 2 at 1k/2k/4k/8k, and 1 each at 16k and 32k, at most `max_batch_probe` 6
  per point. Then 2 discarded warm-ups.
- **Time per launch.** The docs give 74 s for Gemma 4 EP8 at 4,096 x 1 on 8x B300, about 65 s of it fixed (load,
  start, compile) and about 9 s of steps. EP2 loads more weights per rank, so I take 85 s fixed. The 25 steps add
  about 6-27 s at about 15k cluster tok/s, since B200 and B300 are about equal in bf16. That is about 105 s per
  fitting launch, about 95 s per out-of-memory launch, about 100 s per probe and 150 s per cold warm-up. Add about
  10 min of container start, weights from the Volume and the data build for 6 lengths.
- **Total.** About 10,200 s, 2.8 h. GPUs 2 x $0.002081/s = $42.5; CPU and memory about $0.00065/s = $6.7. **About
  $49, about $59 with the 20% margin.**
- **Upper case:** 150 s fixed per launch gives about 15,000 s, about $72, or $86 with the margin. That is close to the
  plan's $90 line, so the first paid job measures one launch's real time and the estimate is redone from it.
- **Reserve** (estimate plus 30%, final run only): $59 x 1.3 = **about $77**. Modal $207.65 - $77 reserve - $10 floor
  leaves **about $120 for profiling and screening**. Add the tokenization final run below (about $2.3), and the 5
  CPU rows again if the organizers allow one submission to hold both (about $2.3).

## 2026-12-07: Suraj's answers, recorded in the plan

- **Dates: upstream's** (4a6c0a60, #444). Cutoff Dec 13, 11:59 PM PT (Dec 14, 7:59 AM UTC). Code and final runs done
  by Dec 12, 12:00 PM ET. Public push Dec 13. OPTIMIZATION_LOOP.md is updated (section 0 and the stop rule).
- **Keep rule (section 7), now all of these:**
  - the median gain is outside noise at the points the idea targets, since the kit counts a point within noise as
    1.0 (a positive median with lower GPU busy time is no longer enough);
  - every other point is inside noise or better;
  - peak memory is no higher at any point;
  - the idea states why it cannot slow down or use more memory at 16k and 32k. Those points do not fit on 2x B200,
    but the judges may run them on B300.
- **Memory (section 6, item 8):** no idea may raise peak memory at any point, since a point that fits on the base and
  not on the head fails the row.
- Tokenization final run approved and spawned (see competition/analysis/gemma-tokenization/NIGHT_LOG.md).

## 2026-12-07: section 2, the harness

Three scripts in this folder, all checked on the Mac (lint, an import of the Modal module, a synthetic trace). None
has run on a GPU yet.
- **modal_sft.py:** the Modal job, from the public image `halo:blackwell-1.3.0` (the repo's version is 1.3.0).
  - `prep` (CPU) downloads the weights once, at the row's pinned revision, to the Volume `halo-gemma-sft`. It builds
    the row's data with the kit of the measured commit (`compare.py data --seq ...`), then spawns the GPU job, so
    nothing on the Mac stays attached.
  - `profile` (2x B200) copies the weights to local disk, so loads read local disk as on a judge's node. Per point
    it runs plain `compare.py measure` launches, then one profiled launch. A point that does not fit is replaced
    once by a fallback point.
  - `analyze` (CPU) reads the traces after the GPUs are released.
  - Every step lands on the Volume, and a rerun after preemption skips the steps already passed.
- **profile_launch.py:** the kit's own launch (launching.py's `launch_env`, `render_config`, `launch_command` and
  `run_launch`) with only the profiler's overrides added: every rank, wait 6, warmup 1, active 10, so the profiled
  steps are 8-17 of 25. Its step times carry the profiler's cost, so timing comes from the plain launches.
- **trace_busy.py:** per rank and per profiled step:
  - wall time, GPU busy time (the union of kernels and copies) and its share, communication time (NCCL and DeepEP
    kernels) and idle time;
  - kernel count, and host syncs (cudaStreamSynchronize, cudaDeviceSynchronize, `_local_scalar_dense`, `nonzero`,
    `item`);
  - time in Halo's named ranges (`ep.dispatch`, `ep.expert_compute`, `ep.combine`, `grad_sync.reduce_bucketed`);
  - the top 20 kernels.

  Checked on a synthetic trace with known answers. TraceLens (`scripts/profiling/trace_report.py`) adds its
  compute/communication/idle workbooks and the collective skew across ranks.

The plan's other harness rules, and how they are met:
- **A and B in the same container, interleaved:** the kit's `run` already launches the two sides in turn for each
  repeat. Screening will use it through upstream's `relaxed_repeats.py preview`, as a downloaded copy.
- **Noise:** base against base, same container, same points, before the first idea is judged. This is the first
  step of the first screening job, not of this one.
- **Two signals:** step time from the kit's `step_times_s`; GPU busy time from trace_busy.py.
- **Weights:** cached on the Volume, downloaded once.

Not built yet: the screening function (base, then A, A+B, ... in one job). It comes after the map, with the first
idea.

## 2026-12-07: section 3, the first paid job (proposed, not started)

One job on the base db5cca3f, which has the same training code as opt/sft-step: the tokenization commits touch only
halo/data/pipeline.
1. `prep` (CPU): the weights to the Volume (about 52 GB, once) and the row's data at 2,048, 8,192 and 4,096 tokens.
2. `profile` (2x B200):
   - 2048x1, the small point: 2 plain launches (the first is cold), then 1 profiled.
   - 8192x1, the big point: the memory model says it fits but tight (154.6 GiB predicted). Same 2 + 1. If it does not
     fit, 4096x2 takes its place, and that is itself the answer to the fit question.
3. `analyze` (CPU): trace_busy.py and TraceLens.

It answers:
- the real launch time (start to first step, steps, exit) for the cost of the final run;
- the real peak memory at 2k and 8k, which replaces the linear model;
- the map of section 3, for a small and a big point, per rank.

**Cost** (per second: 2 B200 $0.004162, 16 cores $0.00021, 256 GiB $0.00057, so $0.00494 for the GPU container):
- prep: about 15 min on 8 CPUs, about $0.20;
- profile: about 1,100-1,400 s. That is about 1 min start, about 3 min to copy the weights, and 6 launches: 2 cold
  at about 150 s, 2 plain at about 100-110 s, 2 profiled at about 150-180 s. About $5.4-6.9;
- analyze: about 25 min on 8 CPUs, about $0.40;
- **about $6-7.5, about $9 with the 20% margin; worst about $14** with an out-of-memory fallback and a preemption
  rerun.

Balance $207.65, minus about $2.3 for the tokenization final run, minus this job: about $196 left. The final-run
reserve of about $77 and the $10 floor are untouched.

Section 3's map is filled in from this job's numbers; nothing is assumed before then.

## 2026-12-07: first paid job sft-profile-1, stopped at the first launches

- Spawned at 13:47 UTC on base db5cca3f. These steps passed:
  - prep: the weights to the Volume `halo-gemma-sft`, and the data at 2k, 4k and 8k;
  - host and weights_local on 2x B200.
- `measure_2048x1_1` and `measure_8192x1_1` both exited 1 before torchrun started:
  `net.ipv4.ip_local_port_range starts at 16000, which leaves 1 test worker(s) no port between 20000 and the range.`
- Cause: the kit's launcher takes its master port from tests/common/ports.py. That pool runs from 20000 to the
  kernel's ephemeral floor, and the floor is 16000 on Modal. modal_bench.py already moves the range with `sysctl`,
  which works in a Modal container (exit 0 in the tokenization runs). The SFT harness did not.
- Fix: 81e3936d. A `ports` step runs that `sysctl` before any launch, and the job stops if it fails.
- Cost: about $0.60. App stopped. A rerun under the same run id skips prep, since the weights and data are already
  on the Volume. It waits for approval.

## 2026-12-07 23:05 UTC: night run starts (Suraj asleep), the envelope

- **Starting balance: $194.22.** That is $207.65 minus today's Modal billing, $13.43 at 23:04 UTC:
  - tokenization: $0.30 (first attempt) and $4.43 (final-eplusi-2);
  - SFT: $0.78 (sft-profile-1, failed attempt) and $7.92 (sft-profile-1 rerun, its analysis still running).
- **Envelope: $40 from now**, so paid work stops before the balance would fall below **$154.22**.
- Each job is at most $10 estimated (worst case) and screening only: relaxed_repeats.py preview or a profiler job.
  No full-row compare.py run, no final run.
- The final-run reserve (about $77) and the $10 floor stay untouched.
- Order of work: the section 3 map, the section 4 table, IDEAS.md with free diagnostics first, then build and screen
  the top ideas one at a time with the section 6 gate and the section 7 keep rule.
- Ideas not tested go to IDEAS_DEFERRED.md.
- Stop by 7:00 AM ET (12:00 UTC), when the envelope is spent, or when all ideas are tested or deferred.

## 2026-12-07 23:30 UTC: section 3, the step map (sft-profile-1, base db5cca3f, 2x B200)

Plain launches (no profiler), window median of steps 6-25:

| point | step | peak alloc / reserved | warm launch |
|---|---|---|---|
| 2048x1 | 0.292 s | 101.85 / 113-114 GiB | 66.3 s |
| 8192x1 | 0.839 s | 151.6 / 165.9 GiB | 80.5 s |

Profiled launches (with_stack on, which roughly doubles host time, so idle and gap times are upper bounds; kernel times are
real). Medians over 9 profiled steps, the first left out:

| | 2048x1 r0 | 2048x1 r1 | 8192x1 r0 | 8192x1 r1 |
|---|---|---|---|---|
| profiled step | 624 ms | 624 ms | 1,034 ms | 1,034 ms |
| GPU busy | 205 ms (33%) | 220 ms | 796 ms (77%) | 793 ms |
| kernels per step | 7,086 | | 7,647 | |

GPU time by kernel family (ms per step, rank 0):

| family | 2048x1 | 8192x1 |
|---|---|---|
| global attention (mem-efficient SDPA, 5 layers, head_dim 512) | 0 (matmul path) | **338.1** (backward 305.5, forward 33.1) |
| elementwise | 35.4 | 92.4 |
| dense GEMM | 23.3 | 75.3 |
| grouped GEMM (experts) | 23.8 | 56.8 |
| AdamWBF16 (`_adam_bf16_sr_kernel`, 3 launches) | 27.9 | 27.9 |
| flex attention fwd + bwd (25 sliding layers) | 11.9 | 46.6 |
| RMS norm | 7.8 | 27.3 |
| permute / sort / route | 7.9 | 25.3 |
| loss / logits | 8.1 | 20.5 |
| multi_tensor_apply (grad-norm `_foreach_norm`, clip) | 12.9 | 12.9 |
| DeepEP dispatch + combine | 13.2 | 25.4 |
| NCCL all-gather + reduce-scatter + all-reduce | 18.5 | 20.0 |

Host syncs per step (from the stacks, trace_stack.py):
- 25 `aten::item` under `_block_sparse_attention`: a Dynamo guard of the compiled `flex_attention` (`<string>(2): guard`)
  reads a tensor value on every sliding-layer call. Which guard is not yet known: the CPU probe could not reach it
  (FlexAttention refuses backward on CPU).
- 3 in Liger's cross-entropy (`cross_entropy_forward` item x2, `cross_entropy_backward` `torch.equal`).
- 4 `cudaStreamSynchronize` in `halo/distributed/fsdp.py` `_agree_unsharded_grad_presence` (a `torch.tensor` and a
  `tolist`).
- 2 in `step_guard._maybe_log_save_evaluate` (the step's loss `.item()`), and 4 `nonzero` in the kit's
  `recording.batch_digest` (the kit's own, not Halo's).

GPU idle gaps by host frame (2048x1, ms per step under the profiler): training_step 70.7, `_run_epoch` 65.8,
gradient-checkpointing input 30.0, FSDP first pre-forward 19.5, `_accumulate_attention_flops` 15.7, Liger RMS norm
15.6, `_padded_rows` 11.0, `unwrap_framework_wrappers` 11.0, `_block_sparse_attention` 10.5. At 8192x1 the gaps total
198 ms, the largest at `_track_num_input_tokens` 65.4 (the step's start) and FSDP first pre-forward 21.0.

What it says:
- At 8,192 tokens the GPU is busy 77% of the step, and 42% of the busy time is the 5 global layers on SDPA's
  mem-efficient kernel (KV heads repeated 8x, sm80 kernel, about 45 TFLOP/s against the GEMMs' hundreds). Past
  `MATMUL_GLOBAL_BUDGET_BYTES` (2 GiB of saved scores; 4096x1 is the last point inside) the global layers leave the
  matmul path. That covers 8192x1 and every batch-max point at or above 2,048 tokens (2048x6 is already 2.4 GiB).
- At 2,048 tokens the step is host-bound: 292 ms plain against about 205-220 ms of GPU work. Host syncs (25 + 3 + 4 + 2)
  and per-parameter Python (FSDP, accelerate unwrap, AdamWBF16 tables) are what is left.
- Most host-side levers are in sensitive paths (`halo/trainers/**`, `halo/distributed/**`, `halo/runtime/**`), which
  need Suraj's informed approval: they go to IDEAS_DEFERRED.md, not tonight's builds.

## 2026-12-07 23:45 UTC: sections 4 and 5, and idea C1 built

- Section 4: STEP_TABLE.md, 16 steps against the 12 questions.
- Section 5: IDEAS.md (ranked) and IDEAS_DEFERRED.md. Most host-side levers sit in sensitive paths
  (`halo/trainers/**`, `halo/distributed/**`, `halo/models/gradient_checkpointing.py`). They are deferred with a
  first test each, not built.
- Idea C1 (chunked matmul attention for causal global layers past the matmul budget) is built on its own branch from
  the base: `opt/sft-chunked-globals` (cba1689c, then b727f773). It touches `halo/models/attention/sdpa_flex_sliding.py`
  (not sensitive), its tests (CPU: `causal_chunks` bounds, exact fp64 match against masked softmax with padded and
  packed rows; GPU: within 1.5x mem-efficient SDPA's error against fp64 at Gemma 4's global shape, a model-level
  match on padded rows, no score-sized save), and agent-docs/optimization/flash-attention.md.
- Gate 1 (idea-chunked-gate, 1x B200, about 2 min): failed.
  - Two failures were the harness's: the port range (tests/common/ports.py) and PYTHONPATH for the GPU scripts.
  - One was the idea's, found by the new fp64 test: the chunk's log-sum-exp and the softmax-backward row sums were
    fixed at fp32. With fp64 inputs, fp64's minimum became -inf in an fp32 log-sum-exp (NaN on fully masked padded
    queries), and the sums lost precision (3.5e-7 off). Fixed in b727f773: both take the score width (fp32 for
    16-bit inputs, unchanged on the GPU path).
- Gate 2 (idea-chunked-gate2) and a one-GPU probe of the flex-attention guard (probe-guard) are running.

## 2026-12-07 23:55 UTC: F1 dropped (probe-guard), and a correction to the map

- probe-guard (1x B200, about 3 min): the 25 `aten::item` per step under `_block_sparse_attention` come from the
  Dynamo guard `___as_tensor(L['scale']).item() == 1.0`. It is a CPU tensor made from the Python float `scale`
  (`dynamic=True` treats the float as an input), so **no GPU sync**. The map's "25 host syncs" was a misread of the
  profiler's op names: the GPU syncs per step are Liger's 3, FSDP's 4 and step_guard's 2, plus the kit's 4
  `nonzero`.
- Decision: F1 is dropped (no sync to remove). The guard's host cost (tens of microseconds per call) is too small
  to pay a screening job.
- Gate 2 never ran (its container had the older bundle, so it could not check out b727f773; no cost beyond seconds).
  Gate 3 (idea-chunked-gate3) is running.
- The screen function now has a 1,900 s ceiling (about $9.40 worst case on B200:2) and writes its launches to the
  Volume as they finish.

## 2026-12-07 23:59 UTC: C1 gate passed; screen-c1 launched

Gate 3 (idea-chunked-gate3, head b727f773):
- ruff check and format on the 3 touched files: pass.
- `tests/gpu/kernels/test_flex_masked_layers.py` (1x B200): all 16 checks pass. They include the new ones:
  - `gemma4_unmasked_globals_match_fp64_no_worse_than_sdpa`: 4 chunks, within 1.5x mem-efficient SDPA's error
    against fp64;
  - `gemma4_padded_globals_run_chunked`: a model on padded rows, chunked on both global layers, matching SDPA;
  - `chunked_global_attention_saves_no_score_sized_tensor`.
- `tests/gpu/kernels/test_sdpa_flex_sliding.py`: all 23 checks pass.
- CPU tests (`test_flex_sliding_masked_layers.py`, `test_attention_dispatch.py`, `test_tp_flex_sliding.py`) on a CPU
  container with CUDA hidden: head 219 passed; base db5cca3f 212 passed. The 7 extra are the new tests.
  - In the GPU container the same set had 9 failures, all in `test_tp_flex_sliding.py` (Mistral, OLMo 3,
    Cohere 2): cuda/cpu device mismatches in `fsdp.py` and `gradient_checkpointing.py`, because CUDA was visible to
    a CPU test. None reaches the chunked path, which needs CUDA queries with head_dim above 256. I did not run the
    base in the GPU container, so "pre-existing" is inferred from the frames, not measured.
- Mutation check: the new fp64 test caught a real bug in the first build (fp32 log-sum-exp under fp64 inputs, NaN
  and 3.5e-7 off), so it fails when the behavior breaks.
- Memory reasoning: the chunked path saves q, k, v (k and v not repeated), the output and an fp32 log-sum-exp. The
  mem-efficient SDPA path it replaces saved k and v repeated 8x (about 0.27 GiB per layer more at 8k). Its transient
  per chunk is about 3 x `CHUNKED_SCORE_BYTES` (256 MiB), whatever the length, so 16k and 32k hold the same transient.
- Balance before the screen: $191.33 ($207.65 minus today's $16.32). Envelope used: $2.89 of $40.

screen-c1: b727f773 against db5cca3f, relaxed_repeats.py preview, 2 repeats a side, at 2048x1 (control: path
unchanged), 4096x2 and 8192x1 (targets). Ceiling 1,900 s, about $9.40.

## C1: chunked matmul attention for causal global layers past the matmul budget

Hypothesis / estimate / diagnostic result:
- At 8192x1, 338 ms of the 1,034 ms profiled step is the 5 global layers on SDPA's mem-efficient kernel
  (about 45 TFLOP/s).
- The estimate was -30% at 8k and similar at the padded batch-max points, with no change at 1k/2k/4k batch 1.

Screening job: screen-c1 (fc-01M99F50N8YJJ7Y3X10SH9TXMW), 2x B200, relaxed_repeats.py preview, 2 repeats a side,
wall 1,210 s.

| point | base tok/s/GPU | head | speedup | noise | step-1 loss b / h | step-1 grad norm b / h | peak alloc b / h | peak reserved b / h |
|---|---|---|---|---|---|---|---|---|
| 2048x1 (control) | 6,760 | 6,882 | 1.018 | 1.5% | 7.42690 / 7.42690 | 410.31 / 410.31 | 101.85 / 101.85 | 114.1 / 114.4 |
| 4096x2 | 11,926 | 13,979 | 1.172 | 4.2% | 6.81892 / 6.83475 | 1352-1378 / 857.2 | 151.7 / 151.3 | 165.4 / 166.3 |
| 8192x1 | 9,660 | 13,370 | 1.384 | 1.0% | 6.69568 / 6.70143 | 337.1-337.5 / 330.2 | 151.6 / 151.2 | 165.9 / 168.4 |

Raw gain over the 3 points: 1.182. The kit's checks (finite_loss, batch_digests, step1_loss, loss_band, loss_mean)
are ok at every point.

Against the section 6 gate and the section 7 keep rule:
- Speed: outside noise at both targets; no point slower. **Pass.**
- Peak allocated: not higher at any point. **Pass.**
- Peak reserved: higher at 4096x2 (+0.9 GiB) and 8192x1 (+1.6 to +2.4 GiB), from the chunk transients in the
  allocator's cache. **Flag.**
- Step-1 grad norm: identical at 2048x1 (same path). At 8192x1, 2.0% lower; base varies 0.13% between its own
  launches. At 4096x2 (padded rows), **37% lower** (857 against 1,352-1,378), and the step-1 loss is 0.23% higher.
  **Fail: the gate asks for the same step-1 grad norm.**
- Padded tokens can reach the gradient through the router aux loss (`_weigh_router_aux_loss` runs every step). A
  difference in what the padded positions compute could therefore move the step-1 gradient. Whether chunked or SDPA
  is the accurate one is not known yet.

Decision (pending a diagnostic): **not kept**. probe-padded (1x B200) compares both against fp64 on a padded batch
of two at Gemma 4's global shape, real and padded query rows apart.

### C1, continued (00:35 UTC): probe, review, control, fix

- probe-padded (1x B200, about $0.5): at Gemma 4's global shape on a right-padded batch of two, chunked and
  mem-efficient SDPA are about equally close to fp64. Errors (chunked / SDPA):
  - output on real rows: 1.66e-3 / 1.33e-3; on padded rows: 1.70e-3 / 1.36e-3;
  - dq 7.2e-3 / 6.2e-3, dk 7.2e-3 / 6.3e-3, dv 2.0e-3 / 2.6e-3;
  - gradient norms equal to fp64's to 4 digits.

  On that mask (every padded query attends its row's real keys) the attention op is not the difference.
- Independent review (a separate agent, read-only). It confirmed:
  - the GQA mapping, the backward math and `causal_chunks`, and the tests' power against mutations of the math;
  - **a real bug: a query row with no allowed key** (all scores at the dtype minimum) keeps the minimum as its
    log-sum-exp, so every key gets probability 1 and the output is the *sum* of the values. SDPA gives 0, the
    matmul path the mean. It does not occur on right-padded rows whose padded queries attend real keys. It occurs
    on a left-padded row, and on any mask with fully masked rows. The CPU fp64 test left those rows out (`live`),
    so it missed it.
  - Stale texts: the registration log, a docs test paragraph, the budget comment.
- diag-matmul-4k2 (2x B200, about $3): base against a diagnostic-only branch with the matmul budget at 4 GiB, so
  4096x2 runs Halo's existing matmul path. **The diagnostic arm did not fit** (about 16 GiB of saved scores), so
  it settled nothing. It added a base data point: step-1 grad norm 1,313.7. Base now ranges 1,314-1,378 across 3
  launches at 4096x2 (4.9%).
- Fix 57513df8: a masked key's probability is set to zero after the exponent, so a fully masked query attends
  nothing (as SDPA, and as an empty chunk). New CPU test `test_a_query_with_no_allowed_key_attends_nothing` on a
  left-padded row: zero output and zero gradients through the padded queries, real queries exact in fp64. Stale
  texts fixed.
- Running now: gate-c1b (1x B200) and screen-c1b (2x B200, 4096x2 and 8192x1, 2 repeats). If the step-1 grad norm at
  4096x2 moves back into base's range, the fully masked rows were the cause.
- Balance $181.52 ($207.65 - $16.52 on Dec 7 - $9.61 on Dec 8 so far). Envelope used: $12.70 of $40.

### C1, continued (00:55 UTC): gate-c1b and screen-c1b on 57513df8

- gate-c1b (1x B200): ruff ok; CPU 207 passed in the two attention files, the new left-padding test included; GPU
  `test_flex_masked_layers.py` all 16 checks pass.
- screen-c1b (2x B200, 2 repeats a side):

| point | base tok/s/GPU | head | speedup | noise | step-1 loss b / h | step-1 grad norm b / h | alloc b / h | reserved b / h |
|---|---|---|---|---|---|---|---|---|
| 4096x2 | 11,801 | 14,077 | 1.193 | 1.9% | 6.81892 / 6.83475 | 1344-1356 / 857.22 | 151.7 / 151.2 | 165.4 / 166.3 |
| 8192x1 | 9,552 | 13,092 | 1.371 | 2.6% | 6.69568 / 6.70143 | 336.9-337.4 / 330.20 | 151.7 / 151.2 | 165.9 / 167.6 |

- The speedups reproduce (1.17 and 1.38 in screen-c1). The fully-masked-row fix left the step-1 numbers exactly
  where they were (857.22 and 330.20), so the real batches hold no fully masked row, and that bug was not the cause.
- **Decision: C1 not kept.** The section 6 gate asks for the same step-1 grad norm. It is 37% lower at 4096x2,
  outside base's own spread (1,314-1,378 over 5 launches), and 2% lower at 8192x1 (base spread 0.2%). The op-level
  probe shows no accuracy loss, but that does not prove the model-level gap benign. This is a risk to correctness,
  which is Suraj's decision.
- One more diagnostic is running: diag-fp32-4k2, base against a diagnostic-only branch (4f9dffb7) where the global
  layers' chunked attention runs in full fp32. It tells which side's step-1 gradient sits nearer an accurate one.

### C1, concluded (01:05 UTC): the fp32 reference

diag-fp32-4k2 (2x B200, 1 launch a side, about $3), at 4096x2, step 1:

| arm | step-1 loss | step-1 grad norm |
|---|---|---|
| base (bf16, mem-efficient SDPA) | 6.81892 | 1,359.5 (1,314-1,378 over 6 launches) |
| C1 (bf16, chunked) | 6.83475 | 857.2 |
| diagnostic: global attention in full fp32 | 6.82191 | 480.5 |

- The step-1 grad norm moves by a factor of almost 3 under any change to the global layers' numerics, a more
  accurate one included, so it does not measure accuracy at this point.
- The step-1 loss does: C1 is 0.19% from the fp32 reference, base 0.04%. C1 is a little less accurate in the model
  (the op-level probe agrees: output error 1.25x SDPA's).
- Decision stands: **C1 not kept**, deferred to Suraj with this evidence (IDEAS_DEFERRED.md). Section 8 record:
  - Commit: 57513df8 on `opt/sft-chunked-globals` (not merged anywhere).
  - Budget: balance before C1's paid work $191.33 | C1 total about $14 (gates, probe-padded, screen-c1, screen-c1b,
    diag-matmul-4k2, diag-fp32-4k2) | balance after about $173.03 | reserve $77 untouched | floor $10 untouched.

## 2026-12-08 01:10 UTC: stop

All ideas are tested or deferred:
- C1 is deferred for a decision.
- F1 is dropped (no sync).
- O1, R1, L1 and C2 are under the noise floor, inside a dependency, or behind C1.
- S1-S6 and L2 are in sensitive paths.

No paid work is left that could pass the keep rule tonight, so I stopped here with the envelope part-spent rather
than spend it on screens that could not pass. The halo-gemma-sft app is stopped and no container is running.

## 2026-12-08 02:30 UTC: C1 reopened, S2 built, S3 dropped (Suraj's instructions of 02:20 UTC)

- **Plan corrected** (OPTIMIZATION_LOOP.md section 6, item 2): the step-1 grad norm is not a kit check. The training
  gate is now the kit's own checks (finite_loss, batch_digests, step1_loss, loss_band, loss_mean), plus the step-1
  loss against an fp32 reference wherever numerics change. C1's earlier "fail" was on the wrong rule.
- **C1, max batch and fit.** The kit searches each batch-max point's batch on the base only (`_resolve_max_batch`) and
  measures the head at that batch, so C1 cannot lower a max batch. The only risk is the head not fitting the
  base's batch.
  - Which points take C1 (budget: B x 16 x S^2 x 6 bytes <= 2 GiB): 4096 at batch 2 or more, 8192 at any batch,
    2048 at batch 6 or more, 1024 at batch 22 or more.
  - Base max batches, predicted from the measured peaks (101.85 GiB at 2,048 tokens/rank, 151.6 at 8,192, so
    8.3 GiB per 1k): 12,288 tokens/rank needs about 185 GiB, above B200's about 178. So 1024xmax <= 8 and
    2048xmax <= 5 (matmul path, C1 not reached), 4096xmax = 2, 8192xmax = 1. Both C1 max points fit on the head
    (screened: reserved 166.3 and 168.4 GiB, allocated lower than base).
  - 16k and 32k on B300 (about 268 GiB): base 16384x1 is 225 GiB, so it has about 43 GiB of headroom. C1 saves
    2 KV heads of k and v per global layer, not 16 (SDPA's repeated copies: about 0.45 GiB a layer less at 16k).
    Its transient is constant in length, and its fp32 dK and dV accumulators are 128 MiB at 16k. So C1's peak
    there is below base's. 32k x1 needs about 350 GiB on the base and fits neither GPU.
- **c1-reopen-probe + c1-reopen-probe2** (1x B200, about $0.72 together): op-level probe at Gemma 4's global shape
  (16 q / 2 KV heads, head_dim 512, scale 1), errors against fp64 per KV group:

| variant | out | dq | dk | dv | fwd+bwd ms (8192x1 / 4096x2 padded) | transient alloc / reserved GiB (8k / 4k) |
|---|---|---|---|---|---|---|
| SDPA mem-efficient | 1.36e-3 | 6.18e-3 | 6.33e-3 | 2.57e-3 | 67.5 / 63.2 | 1.05/0 ; 1.11/0.30 |
| C1 shipped (256 MiB) | 1.25x | 1.16x | 1.12x | 0.77x | 22.0 / 14.6 | 1.07/0 ; 1.20/0.25 |
| C1, 128 MiB | same | | | | 23.9 / 14.7 | 0.76/0 ; 0.89/0 |
| C1, 64 MiB | same | | | | 27.0 / 15.6 | 0.60/0 ; 0.73/0 |
| C1, PV and dQ GEMMs with fp32 output | same to 4 digits | | | | 22.2 / 15.1 | |
| C1, bf16 reduced-precision reduction off | same to 4 digits | | | | 22.3 / 14.6 | |
| **C1, peak-relative forward** | **1.01x** | **0.97x** | **0.93x** | 0.77x | **20.4 / 13.7** | 1.07/0 ; 1.20/0.47 |
| C1, peak-relative, 128 MiB | 1.01x | 0.97x | 0.93x | 0.77x | 22.6 / 13.9 | 0.76/0 ; 0.89/0 |

  - Cause of the gap: C1 rounded normalized probabilities to bf16, so the dominant weight (these scores are very
    peaked) carried its rounding error into the output and, through rowsum(dO * O), into dq and dk. SDPA's
    online softmax weighs keys relative to the row's peak, where the dominant weight is exactly 1. The GEMMs were
    not the cause.
  - **Fix: d851f949** on `opt/sft-chunked-globals`. Forward weights are exp(s - peak), and the output is divided by
    their sum at fp32 width after the value GEMM. The log-sum-exp is peak + log(sum). Backward is unchanged. The
    GPU test bar goes from 1.5x to 1.1x SDPA's error (the shipped 1.25x fails it). The doc bullet is updated.
  - Chunk size: 128 MiB cuts the transient below SDPA's and the op-level reserved growth to 0, at +11% op time at
    8k (about +11 ms a step, about 1.8%) and +1.5% at 4k.
- **test_tp_flex_sliding.py in the GPU container**: 13 failures on base db5cca3f and the same 13 on C1 57513df8
  (Mistral, Cohere 2, OLMo 3 and their MoE variants; device mismatches because CUDA is visible to a CPU test). So the
  failures were there before C1. Run alone the file gives 13, not the 9 seen in the larger set.
- **S2** (approved for building and testing): 2f5381ea on `opt/sft-aux-coef-once`, from db5cca3f.
  `DistributedSFTTrainer._router_aux_loss_coef` is a cached_property, so the aux weight no longer walks the
  model every step. Host probe on Gemma 4's module tree (1,468 modules, meta device): `base_transformers_model`
  takes **6.8 ms a call**, once per step. At 2048x1 (292 ms, host-bound) that is about 2.3%. Tests: the aux-weight
  file passes 10 of 10. Mutation: the new test (`test_the_coefficient_is_found_once_across_steps`) fails on base.
- **S3: dropped.** The wrapper already skips its work when checkpointing is off. Its own cost is 1.34 against
  1.13 us a layer call, so **6 us a forward** over 30 layers. The "30 ms gap" in the step table was the whole layer
  forward nested under its frame, the same misreading as F1.

## 2026-12-08 03:10 UTC: Suraj approves the gate and the screen (about $16), head B, 128 MiB

- **Head:** `opt/sft-c1-s2` @ 7b5404ba = C1 (57513df8, the peak-relative forward d851f949, 128 MiB chunks d0ef9435)
  plus S2 cherry-picked (2f5381ea). Base db5cca3f.
  - The 1k and 2k controls are reported as S2's result, since C1 does not run there.
  - The 4k and 8k points are reported as C1's result, with S2's share noted (6.8 ms a step on the host, so about 1% at
    4096x2 and 8192x1).
- **Chunk size 128 MiB** (`CHUNKED_SCORE_BYTES = 2**27`). The reason: a head OOM at any point fails the whole row on
  the judges' GPUs.
- **Memory reasoning, updated for 128 MiB.**
  - Each chunk's fp32 scores take about 128 MiB at any length, and its backward holds about three times that.
  - Op-level transient at Gemma 4's global shape: 0.76 GiB at 8192x1 and 0.89 GiB at 4096x2 padded. SDPA's is 1.05
    and 1.11 GiB. The op-level reserved growth is 0 at both.
  - Saved tensors: q, k and v (k and v at 2 KV heads, not repeated), the output and an fp32 log-sum-exp. That is
    less than SDPA's saved repeated k and v.
  - So at every length C1's peak, allocated and transient, is below base's global-layer peak. That includes 16k on
    B300, where base has about 43 GiB of headroom.
  - The fp32 dK and dV accumulators grow with length: 64 MiB at 8k, 128 MiB at 16k, 256 MiB at 32k. They are smaller
    than the repeated k and v that SDPA saves, at every length.
- **Harness:** the gate's CPU tests now run with CUDA hidden, as on a CPU host. The screen ceiling is 2,700 s (about
  $13.30).
- **c1s2-gate** (1x B200, at most about $2.6), running:
  - ruff on the 4 touched files;
  - CPU tests: flex-sliding masked layers, attention dispatch, tp_flex_sliding, sft_router_aux_weight;
  - GPU tests: test_flex_masked_layers.py and test_sdpa_flex_sliding.py.

## 2026-12-08 05:58 UTC: c1s2-gate passed; screen-c1s2 started

- c1s2-gate (1x B200), every step passed:
  - ruff;
  - 230 CPU tests with CUDA hidden. `test_tp_flex_sliding.py` passes here too, so its 13 failures in the GPU
    container came from the harness (CUDA visible to a CPU test), not from the code.
  - `test_flex_masked_layers.py`: 16 of 16 checks, including the chunked bar at 1.1x SDPA's error.
  - `test_sdpa_flex_sliding.py`: 23 of 23.
- screen-c1s2: 7b5404ba against db5cca3f, relaxed_repeats.py preview, 3 repeats a side at 1024x1, 2048x1, 4096x2
  and 8192x1. Ceiling 2,700 s (about $13.30).

## 2026-12-08 06:05 UTC: screen-c1s2 failed before any launch; stopped for approval

- Error (preview.log): `a preview takes 1 or 2 repeats a side, got 3: measure 3 or more with
  python scripts/benchmarks/reference/compare.py`.
- Cause: relaxed_repeats.py's preview accepts only 1 or 2 repeats (`PREVIEW_REPEATS`). I proposed 3 without checking
  that guard.
- Proposed fix (committed, not launched): at 3 repeats or more the screen function runs the kit's own
  `compare.py run gemma4-26b-a4b-sft-ep2 --base db5cca3f --repeats 3 --points 1024x1,2048x1,4096x2,8192x1`. That is
  the same launches with no relaxation: a 4-point diagnosis run, not the full row and not a final run. Same
  ceiling, 2,700 s.
- Cost so far: Modal today (UTC) $21.15, against $18.82 before the gate. So the gate and the failed screen together
  cost about $2.33, of the approved ~$16. The app is stopped.

## 2026-12-08 07:44 UTC: screen-c1s2b done (compare.py run, 3 repeats); C1 and S2 not kept

7b5404ba (C1 at 128 MiB, peak-relative, + S2) against db5cca3f, 2x B200, 24 measured launches + 2 warm-ups,
compare.py wall 1,892 s. The app is stopped. No result block (4 points of 12, and 4096x2 is not a row point), as
expected. Kit verdict over the 4 points: gain 1.134, 2 points outside noise, every check ok.

| point | base / head tok/s/GPU | speedup | noise margin | kit checks | step-1 loss base / head | peak alloc base / head GiB | peak reserved base / head GiB (max of 3) |
|---|---|---|---|---|---|---|---|
| 1024x1 | 4,160 / 4,248 | 1.000 (within noise, +2.1% raw) | 11.3% | all ok | 7.16026 / 7.16026 | 101.85 / 101.85 | 110.5 / 109.8 |
| 2048x1 | 7,935 / 8,024 | 1.000 (within noise, +1.1% raw) | 2.4% | all ok | 7.42690 / 7.42690 | 101.85 / 101.85 | 113.5 / 114.1 |
| 4096x2 | 12,082 / 14,479 | **1.198** | 3.4% | all ok | 6.81892 / 6.82670 | 151.76 / 151.30 | 165.4 / 165.0 |
| 8192x1 | 9,879 / 13,630 | **1.380** | 2.0% | all ok | 6.69568 / 6.69557 | 151.60 / 151.21 | 165.9 / 165.2 |

All checks = finite_loss, batch_digests, order, data, step1_loss, loss_band, loss_mean.

**S2 (1k/2k controls): not kept.** Both medians are positive but inside the noise band, which the kit counts as 1.0;
the keep rule says that is not enough. Peak allocated equal; reserved moves ±0.7 GiB between repeats on both sides.

**C1 (4k/8k): not kept, on the fp32 rule.** Speed passes (1.198x and 1.380x, outside noise; S2's share is at most
the ~1-2% seen at the controls), every kit check passes, and peak allocated and reserved are lower at both points. But
at 4096x2 the fp32 reference step-1 loss is 6.82191 (diag-fp32-4k2): base sits 0.00299 below it (0.044%), the head
0.00479 above it (0.070%). The head is farther, so it fails item 2 of section 6. The peak-relative fix moved C1 from
0.19% to 0.070%, not to base's level. No fp32 reference exists at 8192x1 (head and base differ by 1e-4 there).

**Measured launch times** (start to exit, from launch.json): 57-61 s at 1k/2k, 66-79 s at 4k/8k; time to first step
42-55 s. Container setup about 2 min.

**Final-run cost, refined** (2x B200, 12 points, 3 repeats; the same with either head):
- 48 fitting launches x about 68 s = 3,260 s; 24 out-of-memory launches (16k and 32k) x about 55 s = 1,320 s;
  about 20 max-batch probes x about 65 s = 1,300 s; 2 warm-ups and setup with the data build for 6 lengths about
  600 s. About 6,500 s.
- Measured rate: this job cost $9.61 for about 1,950 s, $0.0049/s. **About $32, $38 with the 20% margin.** If an
  out-of-memory launch takes as long as a fitting one: about 7,100 s, $35, $42 with the margin.
- That replaces the $49 / $59 estimate; the $77 reserve covers it.

**Money:** screen $9.61; gate and failed attempt $2.33; **about $11.94 of the approved $16.** Modal today about
$30.76; balance about $160.4. Reserve and floor untouched.

## 2026-12-08 08:10 UTC: C1 kept (Suraj's decision, rule reworded); S2, S1, S4-S6 closed; final head final/sft-c1

- Suraj reversed the C1 decision. The step-1-only fp32 comparison compared two single-step values inside bf16
  noise (0.044% below against 0.070% above). OPTIMIZATION_LOOP.md section 6 item 2 now compares the loss over all
  logged steps and fails only when the head is clearly and consistently farther. The wording changed after this
  result was seen, at Suraj's direction.
- fp32 comparison over all steps, at no cost: diag-fp32-4k2's fp32 launch already recorded all 25 losses on the same
  batches (batch digests equal to screen-c1s2b's). Mean |loss - fp32| at 4096x2, 3 repeats a side (the head is C1 + S2;
  S2 does not change the numerics):

| steps | base | C1 | spread between base repeats |
|---|---|---|---|
| all 25 | 0.0216 (0.0166-0.0305) | 0.0218 (0.0202-0.0233) | 0.0237 |
| 6-25 (measured window) | 0.0163 | 0.0144 | 0.0171 |

  The head is no farther than the base; both differences are far inside the repeat spread. Caveat: one fp32 launch.
  The approved $3 diagnostic was not needed and did not run.
- S2 dropped. S1, S4, S5 and S6 are closed: small host gains cannot pass the noise at the small points.
- Final SFT head: C1 alone, `final/sft-c1` @ d0ef9435 (db5cca3f + C1's 5 commits; 4 files, +374/-16). The screened
  head 7b5404ba differs from it only by S2 (`halo/trainers/sft.py` and its test).
- Full-row final run proposed (base db5cca3f against d0ef9435, about $32-42); not started until the submission's
  combination with the tokenization work is confirmed.

## 2026-12-08 08:40 UTC: submission head final/sft-c1 = C1 merged with final/e-plus-i

- Organizer answer (Dec 7): the e2e gain uses only the main row. Main row: gemma4-26b-a4b-sft-ep2. The
  tokenization and data-processing work stays in the branch and the writeup as extra rows.
- `final/sft-c1` already held d0ef9435 on origin, so rather than rebuild it (a force-push) final/e-plus-i (8275eaad)
  was merged into it: 00a6497d, a fast-forward on origin.
- Checks: `git diff final/e-plus-i final/sft-c1 -- halo` is only `halo/models/attention/sdpa_flex_sliding.py`
  (+178/-6). The whole diff is C1's 4 files, byte-identical to `git diff db5cca3f d0ef9435`. halo/data,
  tests/cpu/data and scripts: no change, so the 5 CPU rows of final-eplusi-2 stand as measured.
- Proposed, not started: a gate (ruff + C1 tests + tests/cpu/data) and then the full-row final run, base db5cca3f
  against 00a6497d.

## 2026-12-08 12:12 UTC: final-sft-c1 approved and launched (gate, then the full row, then one cold measure)

- Approved by Suraj: the gate, then the full-row final run on 00a6497d against db5cca3f, ceiling 10,800 s (about
  $53). Cutoff: Dec 13, 11:59 PM PT (Dec 14, 7:59 AM UTC), upstream 4a6c0a60 (#444); no upstream merge for it.
- Harness: `final` runs `compare.py run` with the kit's defaults (all points, 3 repeats) and report, then one
  `compare.py measure gemma4-26b-a4b-sft-ep2 --point 8192x1` from an empty scratch root and HF cache, with no token
  and online, its wall time for run.minutes (model download and data build included). The gate spawns `final` only
  if every step passes.
- Gate (1x B200): ruff on C1's 3 Python files; pytest -m cpu with CUDA hidden on
  tests/cpu/models/test_flex_sliding_masked_layers.py and tests/cpu/data (coordinated_map's gloo tests included);
  GPU scripts test_flex_masked_layers.py and test_sdpa_flex_sliding.py.

## 2026-12-08 12:43 UTC: final-sft-c1 gate stopped before it finished; final run never spawned

- ruff passed. The CPU step (C1's CPU test + all of tests/cpu/data, 8 CPUs) was at 44% after about 28 min, so
  it would have used up the gate's 3,600 s limit before the GPU tests ran, and the final run, which needs every step
  to pass, would never have started. Stopped at 12:43 UTC. No step failed; no test failure was seen in the live log.
- Cause: my mistake. The scoped-gate rule (run 9, 2026-12-05: the full tests/cpu/data took about 35 min on 32 CPUs)
  says a Modal gate runs only the touched test files plus coordinated_map's gloo tests. I did not raise it when the
  gate was set to tests/cpu/data.
- Cost: about $4.25 (Modal hour 12 UTC).
- Proposed fix: the gate's data tests are the tokenization head's own scoped list (the data test files the
  db5cca3f..final/e-plus-i diff adds or changes, the conventions tests and coordinated_map's gloo tests). The halo/data
  diff between final/e-plus-i and final/sft-c1 is empty, and e-plus-i's gates passed those files.

## 2026-12-08: final-sft-c1b approved (scoped gate, CPU tests on a CPU container, then the final run)

- Approved by Suraj: the scoped gate, then the final run, the cold measure for run.minutes in the same job.
- Standing rule (in OPTIMIZATION_LOOP.md section 4): CPU tests run on a CPU container, never on a GPU container.
- Chain: `cpu_gate` (16 CPUs: ruff, release tokenizers into the HF cache, pytest -m cpu with the port fix) -> `gate`
  (1x B200, the 2 GPU test scripts only) -> `final` (2x B200), each spawned only when every step before it passed.

## 2026-12-08 13:50 UTC: final-sft-c1b stopped at the CPU gate (a test path that does not exist)

- gate_ruff and tokenizers passed; gate_cpu exit 4: "ERROR: file or directory not found:
  tests/cpu/data/test_fused_rejection.py" (a file deleted in c9189e62), no tests ran. The GPU gate and the final run were never spawned.
- Cause: my mistake. I copied the file list from the tokenization work's modal_bench.py; that file was deleted
  by c9189e62 (revert of idea 3) and is not on final/sft-c1. I did not check the paths against the branch.
- Fix: the same list without it. Every other path of the gate exists on 00a6497d (checked).
- Cost: about 2 min of a 16-CPU container, a few cents. App stopped.

## 2026-12-08: relaunch approved (final-sft-c1c); the harness's preflight

- Approved by Suraj: the relaunch with the corrected list, and a local preflight before every spawn.
- modal_sft.py's `_preflight` runs on the launching side before any spawn. It reads the bundle's heads, then requires
  the branch in the bundle, and each commit the job uses (the head, the base, the branch) reachable from a bundled
  head. Every path the job uses must exist at that commit (`git cat-file -e <commit>:<path>`): the gate's ruff
  paths and test files, the kit's compare.py, rows.yaml, the row config, the recipe and sft.py at head and base,
  and this folder's scripts at the branch. One missing path refuses the spawn, with the list.

## 2026-12-08 15:42 UTC: final-sft-c1c done; manifest filled on final/sft-c1

- Gate passed: ruff; CPU container, 318 passed, 11 skipped (7 need the Gemma 4 tokenizer, 4 GLM-4.7-Flash's, neither
  in that container's HF cache), 16 min; GPU test_flex_masked_layers.py and test_sdpa_flex_sliding.py passed.
- Final run (compare.py run, all points, 3 repeats, 76 launches, wall 5,020 s): **gain 1.0766 (+7.66%)**, base
  10,042.5, head 10,811.6 tokens/s/GPU; 4096x2 1.211x and 8192x1 1.384x outside noise; the other 5 fitting points
  within noise; 16k and 32k fit on neither side. Every kit check passed on every repeat. Max batch 8 / 4 / 2 / 1
  at 1k / 2k / 4k / 8k.
- Cold measure of run.command (8192x1, empty root and HF cache, model download and data build): 201 s, so
  run.minutes 3.4.
- Cost: chain c1c about $27.30 (CPU gate, GPU gate, final, cold measure); with the stopped gate ($4.32) and the
  stopped c1b ($0.03), about $31.65. halo-gemma-sft on Modal since Dec 1: about $74.23. Balance about $128.7.
- Manifest on final/sft-c1 (commit after 00a6497d): result block pasted from report.txt unedited (diff checked),
  run, category sft-step-time, UltraChat, partner.used, artifacts, notes, limitations, reference_row.
  final_review stays false.

## 2026-12-08 evening: safe submission on final/sft-c1; plan to the freeze

- final/sft-c1 @ 33dc6a52 (origin only): manifest, SUBMISSION.md v8, WRITEUP_v7.md, this folder copied in. halo,
  scripts and tests unchanged from 00a6497d. Voice scan clean; check_links OK (two code spans in this log made plain).
- Dates (Suraj): code freeze Dec 11 evening ET; a new final run Dec 12 only if the head changes; publish Dec 13.
  Cutoff Dec 13, 11:59 PM PT.
- Budget: balance about $128.7. Keep about $45 for a second final run plus the $10 floor, so about $73 for
  screening. Ask before each job.
- Next, in order: (a) C1's op probe against the matmul path at 2048x4 and 4096x1; (b) profiles of 1024x8, 2048x4
  and 4096x1; (c) the fixed per-step costs against the noise at 2k x 1. The ranked list goes to Suraj before any build.
- (c) from the existing profile (sft-profile-1, 2k x 1; final run 244 ms a step, noise 2.4-2.8%, so about 6-7 ms):
  - S4 grad norm: 12.9 ms of GPU for about 26 GB of bf16 gradients, about 2 TB/s against 8 TB/s; at the bound about
    3.3 ms, so up to about 9.6 ms (about 4%) if it is on the step's critical path (it runs after backward, before
    the step guard's sync). Sensitive path.
  - AdamWBF16: 27.9 ms in 3 launches, already near the HBM bound for its traffic; only O1's host tables remain (under
    1%).

## 2026-12-08 17:35 UTC: probe-matmul (a) and profile-max (b)

**(a) probe-matmul** (1x B200, matmul_probe.py on 00a6497d; one global layer forward+backward, chunked / matmul):
- 1024x8 1.343 (no mask) / 1.478 (padded); 2048x4 0.949 / 1.075; 4096x1 0.837 / 1.113.
- Gradient error: the matmul path's dq is 0.45x mem-efficient SDPA's; the chunked path's equals SDPA's (2.1x the
  matmul path's). Held for backward: chunked 0.13-0.25 GiB a layer against matmul 0.88-1.63.
- Decision (Suraj): closed. The threshold stays at the budget; the evidence is in WRITEUP_v7 section 5.

**(b) profile-max** (2x B200, base db5cca3f, 1 plain + 1 profiled launch per point; trace_phases.py on rank 0).
GPU kernel time per profiled step, ms (2048x1 and 8192x1 from sft-profile-1):

| family | 2048x1 | 1024x8 | 2048x4 | 4096x1 | 8192x1 |
|---|---|---|---|---|---|
| SDPA mem-efficient (sliding at 1k; global at 8k) | 0 | **138.4** | 0 | 0 | 338.1 |
| flex attention fwd+bwd (sliding) | 11.9 | 0 | 48.1 | 23.0 | 46.6 |
| elementwise | 35.4 | 97.3 | 114.3 | 67.0 | 92.4 |
| dense GEMM | 23.3 | 80.1 | 83.3 | 47.0 | 75.3 |
| grouped GEMM + GLU | 26.0 | 66.6 | 66.5 | 38.8 | 64.2 |
| AdamW | 27.8 | 29.9 | 29.9 | 29.6 | 27.9 |
| grad norm (multi_tensor_apply) | 12.9 | 12.9 | 12.9 | 12.9 | 12.9 |
| RMS norm | 7.8 | 27.7 | 27.7 | 14.4 | 27.3 |
| DeepEP dispatch + combine | 13.2 | 22.4 | 27.0 | 37.9 | 25.4 |
| sum | 206.0 | 570.3 | 506.5 | 354.1 | 800.6 |
| plain step (final run base rate) | 244 | 600 | 539 | 362 | 835 |

- **1024x8: the sliding layers run SDPA's memory-efficient kernel with a dense mask, 138 ms a step (24% of the
  GPU's work).** `_flex_serves` takes a masked call only when the queries outnumber the window
  (`query.shape[-2] > max(window, _TILE)`), and Gemma 4's window is 1,024, so rows of exactly 1,024 tokens fall to
  SDPA, which Gemma 4 pins to mem-efficient. gemma4.md measures mem-efficient with its dense mask at 8.5x flex at
  2,048 tokens.
- The max-batch points are GPU-bound: GPU work is 95% (1024x8), 94% (2048x4) and 98% (4096x1) of the plain step.
  Host fixes cannot help them.
- 2048x4: a 61 ms idle gap per profiled step in `_block_sparse_attention`, which calls compiled flex once per batch
  row (4 calls a layer a pass). Mostly hidden in the plain step (539 ms against 507 ms of GPU work).
- 4096x1: rank 0 waits in DeepEP dispatch (29.5 ms against rank 1's 7.7) and reduce-scatter (17.1 against 6.9): the
  kit's rows give the ranks different token counts. The row's data, not ours.
- Cost of (a) and (b): about $11.18 (Modal hours 16 and 17 UTC), against my estimate of $8 (at most $10). The overrun is
  mine: each profiled launch took about 10 min (the profiler with Python stacks), not the 1.5 min I priced, and the
  TraceLens pass ran about 15 min on the CPU container. Balance about $117.5; with the $45 reserve and the $10 floor,
  about $62.5 is left for screening. App stopped.

## 2026-12-08 22:00 UTC: probe-sliding failed at setup; the elementwise split

- probe-sliding (A1 op probe, 1x B200) exit 1 before any GPU work: `OSError: We couldn't connect to
  'https://huggingface.co' to load the files, and couldn't find them in the cached files.` Cause (mine):
  `AutoConfig.from_pretrained(MODEL)` offline with no revision, and the Volume's cache holds the pinned snapshot with
  no refs. Fix committed (revision 4d7ae498...), not launched. Cost about $0.3. App stopped; waiting for approval.
- Elementwise split (TraceLens ops_unique_args, rank 0, ms per profiled step, grouped by what the op does):

| group | 1024x8 | 2048x4 | 4096x1 | 8192x1 |
|---|---|---|---|---|
| RoPE, query heads (rotate_half: mul, cat, neg, add) | 23.2 | 22.5 | 10.7 | 21.9 |
| RoPE, key heads (same ops at 8 heads; in "other") | about 9 | about 9 | about 4.5 | about 9 |
| logits: fp32 cast and softcap over the 262,144 vocab | 20.0 | 19.9 | 10.9 | 19.9 |
| accumulate into a 128-entry bf16 tensor, once a layer (65,536 values each) | 11.5 | 11.6 | 6.3 | 11.7 |
| global matmul attention: masked_fill, softmax, casts | 11.4 | 24.5 | 25.3 | 1.9 |
| expert-gradient divide in grad_sync (div_ over the expert grads) | 7.0 | 7.0 | 7.0 | 7.0 |
| KV repeat for mem-efficient SDPA and its backward sum | 8.7 | 0 | 0 | 0 |
| flex per-row contiguous copies | 0 | 7.3 | 3.1 | 6.2 |
| other (residual adds, scales, router topk, ...) | about 48 | about 56 | about 32 | about 50 |

## 2026-12-08 22:45 UTC: A1 probe, the free checks, A1 built (sprint mode)

Sprint mode from Suraj (2026-12-08): $55 beyond the $10 floor and the ~$45 final-run reserve without asking, jobs
under $5, screens up to $15; code freeze Dec 11, 8 PM ET.

- probe-sliding2 failed (per-layer config fields refuse a global read: `AmbiguousGlobalPerLayerAttributeError`); fixed
  to read the sliding layer's own config. probe-sliding3 ran. Jobs since 21:00 UTC: $0.85 (billing report).
- A1 probe (B200, sliding shape 16 q / 8 KV heads, dim 256, window 1,024; per layer, forward + backward):

| shape | SDPA mem-eff + mask | flex | matmul | flex held / layer | matmul held / layer |
|---|---|---|---|---|---|
| 1024x8 causal | 5.975 ms | 3.453 (0.58x) | 3.353 (0.56x) | 0.125 GiB (SDPA 0.204) | 0.820 GiB |
| 1024x8 padded | 5.971 | 3.378 (0.57x) | 3.333 (0.56x) | 0.125 | 0.820 |
| 1024x1 causal | 1.794 | 0.781 (0.44x) | 0.635 (0.35x) | 0.016 (SDPA 0.025) | 0.103 |
| 1024x1 padded | 1.809 | 0.764 (0.42x) | 0.630 (0.35x) | 0.016 | 0.103 |

  Errors vs fp64 relative to SDPA: flex out 1.00 dq 0.96 dk 0.92 dv 0.76; matmul 1.25 / 0.48 / 0.47 / 0.76. Dynamo
  counters added by the 1,024 calls after the warm-up's calls: none. Choice: flex (the matmul path holds 20.5 GiB over
  25 layers at 1024x8, a peak-memory rise).
- A1 built on opt/sft-fusions (e6214c94, from final/sft-c1): `_flex_serves` drops the window term (a row within the
  window is a causal masked call, as a full layer's already is); the window parameter goes; tests and the
  flash-attention page updated. Not screened yet.
- Free checks (two read-only agents, verified against the code):
  - RoPE: upstream Liger's Gemma 4 applier refuses rope (its kernel takes q and k together; Gemma 4 ropes q before k
    exists, and kv-shared layers skip k). Global layers use proportional rope (partial 0.25): still full-width
    rotate_half with zero-frequency pairs, so a single-tensor fused kernel is exact up to rounding.
  - Logits: the row loads the composite Gemma4ForConditionalGeneration; Halo's dispatch keeps CE (not fused linear CE)
    for a wrapper head; transformers' ForCausalLMLoss makes the fp32 copy. Liger CE and FLCE take a softcap in-kernel;
    Halo's fused_head_ce_sum already passes Gemma's softcap on other paths.
  - 128-entry accumulate: `per_expert_scale[top_k_index]` in the upstream router; aten's deterministic index_put
    accumulate sorts. Fix: same gather forward, backward a one-hot fp32 matmul (deterministic).
  - Global glue: masked_fill + softmax + casts at fp32 over the scores, about 62 bytes moved per score fwd+bwd; a
    fused Triton kernel moves about 12.

## 2026-12-09 01:30-02:30 UTC: decisions, builds, gate-fus1

Suraj's decisions (2026-12-08): A1 kept, its gate takes every family's flex/sliding tests; build #2 (RoPE) and #4
(router accumulate); #3 only as #3b (keep lm_head, Liger CE with the softcap in-kernel on bf16 logits, softcapping
families only, all metrics kept), deferred if it loses a metric; #5 in a second chain; #6 approved (sensitive) with
conditions: power-of-2 divisor only, identical grad norm and clipping, its own chain step. Screen: 4 points (1024x8,
2048x1, 4096x1, 8192x1), chain base -> A1 -> A1+RoPE+router -> +#6, accuracy tests first.

- #3 deferred: sft.py's metrics read outputs.logits after the forward computed the loss; Liger CE writes its
  gradient into its input in place, so bf16 logits fed to it are overwritten before the metrics read them, and with
  the softcap moved into the kernel outputs.logits holds the pre-softcap logits, so the entropy metric would change.
- opt/sft-fusions (from final/sft-c1 ec13f019):
  - e6214c94 A1: FlexAttention takes masked rows within the window.
  - adc4c56d #2+#4: halo/kernels/rotary.py (fused rotary, one launch per direction, warmed at load through the
    family warm-up registry; HALO_FUSED_ROTARY=0 keeps eager) and halo/models/families/gemma4.py (the rotary swap;
    the router's per_expert_scale lookup with an fp32 masked-sum backward, deterministic). GPU test
    tests/gpu/kernels/test_gemma4_fused_kernels.py.
  - c9cd942c #6 (sensitive: grad_sync.py, grad_clipping.py): the single-group expert divide goes to AdamWBF16's
    grad scale (defer_grad_divide) when the divisor is a power of 2, expert_tp_size is 1 and AdamWBF16 steps every
    expert; the clip multiplies the expert bucket's squared norm by 1/d^2. Identity test (CPU eager and GPU fused):
    the trainer's own sweep, clip and step with and without the fold, grad norm, params and moments bitwise, at
    divisors 2 and 4, clipping, coefficient one and clipping off.
- #5: halo/kernels/masked_softmax.py does not fit (it is a flash-style recompute from scores and log-sum-exp; the
  matmul path's speed comes from saving the probabilities). Needs its own forward and backward kernels.
- gate-fus1 (adc4c56d): ruff, the flex/sliding CPU tests of every family + conventions on a CPU container, then on
  1x B200 the Gemma 4 kernel test and the 5 flex/sliding GPU tests. Running.

## 2026-12-09: gates for the fusions branch

- gate-fus1 (adc4c56d): ruff, then on a CPU container 585 passed and 48 skipped in 900 s across the flex/sliding CPU
  tests of every family (Mistral, Cohere 2, OLMo 3, Step-3.7, Laguna, Inkling 2, Gemma 4, ...) and the conventions
  tests; the skips are structural (families no run takes to FA4). On 1x B200: test_sdpa_flex_sliding,
  test_flex_masked_layers, test_attention_warmup_per_layer_heads and test_reward_scorer_flex_sliding passed.
  test_gemma4_fused_kernels failed at the harness decorator (my error, no check ran);
  test_softcap_window_attention needed --family, which the gate did not pass (harness now takes path::args).
- gate-fus2 (5e8c75d4): CPU 204 passed (the #6 optimizer, clip hand-off, EP divide-once, bitwise harness, step
  guard tests). GPU: test_expert_divide_fold passed (fused step, bitwise), test_adamw_bf16 passed,
  test_softcap_window_attention passed for gemma2, gemma2_hd128 and gemma3_text. test_gemma4_fused_kernels: all five
  op checks passed; the whole-model check failed with the embedding gradient 10.6% apart between the patched and
  upstream bf16 models. Cause: a rounding change flips some of the tiny bf16 MoE's top-k selections. Fixed
  (ae666694) to compare each bf16 model with the fp32 one.
- gate-fus3 (ae666694): test_gemma4_fused_kernels passed, all six checks.
- Spend: $0.85 on 2026-12-08 since sprint mode, $3.22 on 2026-12-09 (UTC) so far; about $4.07 of the $55.

## 2026-12-09 12:48 UTC: chain-b1 (option B, approved ~$21)

Suraj: option B with launches interleaved per point (s0 s1 s2 s3, s0 s1 s2 s3, ...); its verdicts are for screening
only, the final run is a real compare.py run with the kit's report.

- Steps: s0 = ec13f019 (final/sft-c1; halo/scripts/tests identical to 00a6497d, the final run's head), s1 = e6214c94
  (A1), s2 = adc4c56d (A1 + RoPE + router; the router's fp32 backward is in it, gemma4.py:45), s3 = ae666694 (s2 +
  #6 c9cd942c + test-only commits). The router change passed after it was made: gate-fus2 (5e8c75d4) and gate-fus3
  (ae666694) ran expert_scale_lookup and the whole-model check; halo changes adc4c56d..ae666694 are #6's three files
  only.
- Job: 2x B200, points 1024x8, 2048x1, 4096x1, 8192x1, 3 repeats, one unmeasured warm-up launch, 49 launches;
  timeout 6,000 s (worst ~$29.5), expected ~$20. Report: chain_report.py (kit's noise_margin, adjacent steps).

## 2026-12-09 12:52 UTC: #5 built (257609cb), gate-fus5

- #5: the matmul global path's scale, mask and softmax as one Triton launch per direction
  (halo/kernels/score_softmax.py, warmed at load; saved bytes unchanged at 6 a score). Not a sensitive path.
  masked_softmax.py does not fit: it is backward-only (probabilities rebuilt from a saved log-sum-exp per tile), with
  no forward, and this path saves the fp32 probabilities instead.
- gate-fus4 was spawned before the redeploy (its bundle lacked 257609cb), so it cannot check out; gate-fus5 replaces
  it. Gate: ruff, the CPU flex tests on a CPU container, then test_score_softmax, test_sdpa_flex_sliding,
  test_flex_masked_layers, test_attention_warmup_per_layer_heads on 1 GPU (~$1).
- 13:20 UTC: gate-fus5 failed at checkout too (worktree add 257609cb, exit 128): its container ran the image from
  before the redeploy, though the bundle holds 257609cb. gate-fus6 respawned; it checked out and passed ruff.
  gate-fus4 and gate-fus5 each died in seconds (~$0.01).
- chain-b1 at 1024x8 (3 rounds): every step within noise of the one before (margins 2.8-7.7%, repeat spread up to 3%);
  medians 13,389 / 13,331 / 13,729 / 13,751 tok/s/GPU; peak alloc 154.3-154.6 GiB; step-1 loss identical across a
  step's rounds.
- 13:45 UTC: gate-fus6 failed its CPU half: 3 tests of test_attention_warmup_geometry (step3p7, laguna, mistral) call
  warm_flex_sliding_kernels on a CPU device, and #5's softmax warm-up launched Triton there ("0 active drivers").
  Fix 9d7cfc03: warm only on CUDA, where the matmul path takes the fused kernel (it checks q.is_cuda). 244 others
  passed. gate-fus7 spawned on 9d7cfc03 (~$1).
- ~13:35 UTC: gate-fus8 (9d7cfc03) PASSED: ruff; CPU flex tests (incl. the 3 warm-up geometry tests that failed on
  gate-fus6); GPU test_score_softmax, test_sdpa_flex_sliding, test_flex_masked_layers,
  test_attention_warmup_per_layer_heads. gate-fus7 died at checkout: spawned ~1 min after a deploy, it ran the old
  bundle, as gate-fus5 did. Rule: spawn at least ~3 min after a deploy.
- chain-b1 at 2048x1: every step within noise (margins 3.9-12.7%); medians 6,786 / 6,638 / 6,940 / 6,779; peak alloc
  101.85-101.86 GiB; step-1 loss: A1 = base, #6 = its parent bitwise, RoPE+router +0.06%.

## 2026-12-09 14:00 UTC: chain-b1 done, app stopped

48 measured launches + 1 warm-up, all exit 0, 12:48-13:59 UTC (~71 min on 2x B200, ~$21). Report:
results/chain-b1-report.md (chain_report.py in the image, the kit's noise_margin). Screening only.

| point | A1 vs base | +RoPE+router vs A1 | +#6 vs RoPE+router |
|---|---|---|---|
| 1024x8 | 0.996 (2.8%, noise) | 1.030 (7.7%, noise) | 1.002 (8.5%, noise) |
| 2048x1 | 0.978 (12.7%, noise) | 1.046 (8.1%, noise) | 0.977 (3.9%, noise) |
| 4096x1 | 1.021 (9.7%, noise) | 1.028 (6.3%, noise) | 1.012 (3.7%, noise) |
| 8192x1 | 1.000 (1.0%, noise) | **1.066 (1.3%, faster)** | 0.995 (3.1%, noise) |

Peak alloc unchanged by every step (largest move 0.3 GiB, A1 at 1024x8, down). Every step's batches match base.
Step-1 loss: A1 = base except 1024x8 (+0.11%); RoPE+router moves it 0.06-0.26%; #6 bitwise equal to its parent.

Decisions (keep rule unchanged: a step is kept on a point outside noise in its favour and none against):
- RoPE + router: KEEP (8192x1 +6.6% outside a 1.3% margin; medians up 2.8-4.6% at the other three).
- #6: DROP. No point outside noise; medians 1.002 / 0.977 / 1.012 / 0.995. Its ~7 ms/step saving is under 1% at
  every point, below what 3 repeats resolve. Sensitive-path change, so dropping it also drops that risk.
- A1: NO GAIN SHOWN at the four screened points (all within noise, medians 0.978-1.021). Its probe's largest win was
  at 1024x1, which this screen did not cover. Decision is Suraj's: see the summary.

Spend: chain ~$21, gates fus4-8 ~$3 -> ~$28 of the $55 sprint budget used.

## 2026-12-09 16:14 UTC: chain-b2 (approved ~$15)

Suraj: RoPE + router kept; #6 dropped (head = adc4c56d + later work, without #6); A1 undecided, kept in the head
meanwhile; 1024x1 check skipped (its noise is ~11%).
- Head: opt/sft-head 90ccff48 = adc4c56d + test fixes (5e8c75d4's Gemma 4 half, ae666694) + #5 (257609cb, 9d7cfc03).
  Its tree equals the gated 9d7cfc03 minus #6's 8 files (git diff 9d7cfc03 90ccff48: #6 removals only).
- Job: adc4c56d vs 90ccff48 interleaved at 1024x8, 2048x1, 4096x1, 8192x1, 3 repeats + warm-up; then one profiled
  launch of adc4c56d at 1024x8 and trace_busy over it (attention kernel families, and launch.log for A1's
  "not the call the FlexAttention warm-up compiles" warning).
- A1 so far (free): transformers 5.24.1 does not skip a sliding mask at kv_length >= window, the row does not pack,
  and key_intervals takes padded rows, so neither a missing mask nor padding explains 0.996. The profile decides.

## 2026-12-09 17:20 UTC: chain-b2 done, app stopped

24 measured launches + warm-up + 1 profile, all exit 0, 16:14 to about 17:10 UTC (~$16.5 on 2x B200, plus the CPU
trace_busy pass). Report: results/chain-b2-report.md. Screening only.

| point | #5 (90ccff48) vs adc4c56d | margin | verdict | step-1 loss |
|---|---|---|---|---|
| 1024x8 | 1.048 | 10.3% | within noise | +0.17% |
| 2048x1 | 0.990 | 1.2% | within noise | +0.33% |
| 4096x1 | 1.052 | 6.2% | within noise (every #5 launch above every base one) | +0.14% |
| 8192x1 | 0.992 | 3.1% | within noise (#5 does not apply: chunked path) | 0 |

- #5: NOT KEPT. No point outside noise in its favour; keep rule unchanged. Peak memory unchanged (within 0.07 GiB).
- A1 profile (adc4c56d, 1024x8, rank 0, 10 profiled steps): mem-efficient SDPA 0 ms (base had 138.4); FlexAttention
  47.1 ms. No "not the call the warm-up compiles" warning in launch.log. A1 triggers.
  GPU kernel time 469.7 ms/step against the base profile's 570.3, yet the plain step is unchanged (~605 ms vs 600):
  the point turned host-bound. The per-row loop in `_block_sparse_attention` (one compiled flex call per batch row,
  8 a layer a pass, plus `_padded_rows` copies and the `torch.cat`) costs 174 ms/step of host time under the
  profiler, against the single SDPA call per layer it replaced.
- Correction: the 200 `Tensor.item` calls per step under `compile_wrapper > guard` are the guard
  `___as_tensor(L['scale']).item() == 1.0` on a CPU tensor (probe-guard, 2026-12-07): no GPU sync. Not the cause.
  The real syncs in the flex path are 8 per step in key_intervals (one per row, on the first sliding layer).
- Spend: ~$45 of the $55 sprint budget.

## 2026-12-09 20:05 UTC: batched A1 built, gate-bat2 (4b2c3f16)

- Decisions (user): #5 dropped; A1's batched fix approved; no more numerics changes after it.
- e51c4b16 on opt/sft-head: one FlexAttention call per layer over every row, under one BlockMask with a batch dim
  (bounds `[B, Q]`, mask_mod reads `first[b, q]`), built at one host sync per mask instead of one per row; no per-row
  pads or cat. Warm-up compiles at batch 1 and batch 2 (Dynamo specializes size 1): 4 graphs per call, not 2. New GPU
  test: the batched call gives each row's output and dQ/dK/dV bit for bit as the row alone does.
- Mistake caught: e51c4b16 sat on #5's commits (898393ed, 90ccff48), which were dropped. Reverted both (2dea2a5d,
  4b2c3f16, no history rewrite): 4b2c3f16's tree = 528f0f93 (adc4c56d + test-only fixes) + the batched fix, 7 files.
- gate-bat1 (e51c4b16) stopped after ~1 min; stopping its container made Modal retry the call on a new container
  (20:02), stopped too. Its CPU half had already shown failures (F) in test_flex_sliding_masked_layers. Lesson: cancel
  the function call, not only its container. Cost ~$0.10.
- gate-bat2 (4b2c3f16): ruff; CPU flex_sliding_masked_layers, attention_warmup_geometry, flex_sliding_autocast on a
  CPU container; GPU test_sdpa_flex_sliding, test_flex_masked_layers, test_attention_warmup_per_layer_heads on 1 B200.
- 20:11 UTC: gate-bat2 failed its CPU half: 10 `test_the_flex_model_matches_the_sdpa_model[*-padded]` cases asserted
  one kernel call per layer per row (2 rows); the batched path makes one per layer. Only that count failed (the
  numerics check was not reached). Fix 02986eed: count one call per layer (CPU test, and the GPU padded Step-3.7
  check). ~$0.3.
- 20:34 UTC: gate-bat3 (02986eed): ruff, CPU (242 + the 10 fixed, all pass), GPU test_sdpa_flex_sliding PASS (incl.
  the new bit-for-bit batched-vs-row check, the no-recompile sweep over batches 1-3, and the graph count 4 per call),
  test_attention_warmup_per_layer_heads PASS, test_flex_masked_layers: every correctness check PASS, one count FAIL
  (`a_warmed_gemma4_past_the_budget_runs_without_compiling`: 4 graphs, asserted 2 per call). Fix a8f4f7cd. ~$1.5.
- 20:38 UTC: gate-bat4 (a8f4f7cd): test_flex_masked_layers on 1 GPU (~$0.6).
- 20:47 UTC: gate-bat4 (a8f4f7cd) PASSED: ruff, CPU, GPU test_flex_masked_layers (16 checks). With gate-bat3, every
  check of the scoped gate has passed on a8f4f7cd's code (a8f4f7cd differs from 02986eed by one test assertion).
  Gates bat1-bat4: about $2.5. Sprint spend about $47.5 of $55.
- Screen (approved points 1024x8, 2048x4, 4096x2; adc4c56d vs a8f4f7cd; 3 repeats interleaved; 19 launches with the
  warm-up) estimated at ~45 min on 2x B200, ~$13-14 (worst ~$16): it would take the sprint past $55 (~$61), so it
  waits for approval. 2048x1 control: +6 launches, ~+$4.

## 2026-12-09 22:15 UTC: screen approved (no 2048x1 control); recompile check

- Approved: chain-b3, adc4c56d vs the batched head at 1024x8, 2048x4, 4096x2, 3 repeats interleaved, ~$13-16,
  past the $55 sprint cap (reserve and floor untouched). Condition: no Dynamo compile mid-run.
- 2b09db84 (test only): the no-compile test also runs 1024 x 8, 2048 x 4 and 4096 x 2 (grad and no-grad).
- 22:19 gate-bat5 (2b09db84), ~$0.5: ruff, CPU autocast, GPU test_sdpa_flex_sliding. The no-compile test PASSED at
  batches 8, 4 and 2 (error_on_recompile). one_batched_call_matches_each_row_alone FAILED (batched dq != row alone).
- 22:28 diag-bat (diag_batched.py, 1 GPU), ~$0.2: in a clean process, test shapes and row shapes (head_dim 256, window
  1024), both orders: out/dq/dk/dv batched == row alone bit for bit, and each repeats bit for bit.
- Cause of the gate failure: earlier checks in the test file take _compiled_flex past Dynamo's recompile limit (8; both
  gate logs warn "hit config.recompile_limit (8)"), where a call can run unfused flex; the check then compared compiled
  against unfused. Test isolation, not the kernel. 93003b0e (test only): the check resets Dynamo first.
- 104c9dee (harness): chain launches export TORCH_LOGS=recompiles and keep launch.log, to grep for mid-run compiles.
- 22:30 chain-b3 spawned on 2b09db84 (halo/ identical to 93003b0e) vs adc4c56d.
- 22:34 gate-bat6 (93003b0e), ~$0.5: test_sdpa_flex_sliding run twice.
- 22:38 gate-bat6 (93003b0e) PASSED twice (test_sdpa_flex_sliding, two processes).
- 23:00 chain-b3 done (22:30-23:00, ~$9-10; screening only). s0=adc4c56d, s1=2b09db84 (halo/ = 93003b0e):

| point | s1 vs s0 | noise | verdict | peak alloc GiB s0/s1 | step-1 loss (both) |
|---|---|---|---|---|---|
| 1024x8 | 1.2538 | 3.6% | faster | 154.27 / 154.24 | 7.065040 |
| 2048x4 | 1.0858 | 4.1% | faster | 158.08 / 158.03 | 7.024626 |
| 4096x2 | 1.0214 | 3.2% | within noise | 151.23 / 151.18 | 6.824157 |

- Recompile check (TORCH_LOGS=recompiles, all 19 launch.logs): zero recompiles after "Running training". s1 logs
  graphs [0/0]-[0/3] (grad mode x batch 1/2), s0 [0/0]-[0/1], all inside the warm-up, before "Compiled the
  sdpa_flex_sliding FlexAttention kernels". Steps 2+ losses vary run to run within each commit alike (base step 3:
  1.55-1.795).
- Decision: KEEP the batched fix. Kept head: 93003b0e (opt/sft-head). Its competition/ equals final/sft-c1's.
- Sprint spend ~$58 (past $55 as approved for the screen). Next: the final run, on approval.

## 2026-12-10 02:29-05:01 UTC: final-sft-b1 (approved) FAILED the kit's loss checks

- Job: gate on 93003b0e (ruff over the 25 changed .py; the CPU list on a CPU container; GPU test_sdpa_flex_sliding,
  test_flex_masked_layers, test_gemma4_fused_kernels) PASSED, then compare.py run (base db5cca3f, head 93003b0e,
  kit defaults), report, cold measure (302 s). TORCH_LOGS=recompiles on every launch. Wall 6,489 s for the run.
- Kit verdict: pass false. Gain 1.145 (+14.5%, 5 points outside noise), but 6 check failures:
  1k x1 loss_band + loss_mean, 1k x8 loss_band, 4k x1 loss_band, 4k x2 loss_band, 8k x1 loss_mean.
  step1_loss passed everywhere. loss_band fails at step 2 (step 3 at 4k x2), every head repeat alike: a systematic
  change of the first update, not noise. Not rerun with --repeats 5: the kit suggests it for noise, which this is not.
- Recompile check: 42 measured launch.logs, 0 recompiles after "Running training" (base 1 per rank, head 3 per rank,
  all in the warm-up).
- Cause, from chain-b1's recording.json (per-step losses, step-1 grad norm; s0 ec13f019, s1 A1, s2 +RoPE+router):
  - 1024x8: A1 moves step 2 from 2.42 to 2.28 and grad norm 598 -> 431 (sliding layers' padded rows now on flex).
  - 4096x1: RoPE+router moves step 2 from 1.856 to 1.978 and grad norm 291 -> 836; 8192x1 step 2 1.77 -> 1.83.
  - My screening miss: chain_report showed step-1 loss only; the step-2 loss and grad norm were in recording.json.
- Not submitted; manifest, SUBMISSION.md and the writeup stay on final-sft-c1c (+7.66%, every check passed).
- Cost: run ~116 min on 2x B200 (~$35) + gate ~$2: ~$37 of the ~$45 final reserve. Sprint total ~$95.
  Left: ~$8 of the reserve plus the $10 floor. No container running (05:02 UTC).
