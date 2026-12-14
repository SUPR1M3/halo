# Chunked matmul attention for Gemma 4's global layers in Halo SFT

Team lead: @SUPR1M3

This is my submission for the opt-gemma track (category sft-step-time, model `google/gemma-4-26B-A4B-it`). The row
I chose to try to optimize is `gemma4-26b-a4b-sft-ep2`: SFT on 2 B200 with EP2. The code is on the branch `submission/opt-gemma`.
The same branch also makes data processing and tokenization faster. I measured those as extra rows and describe them
in Part B. Only the main row counts for the score, so Part A is the important part.

I have tied every number in the writeup below to the run that produced it, a `compare.py report`, a probe's output, or the
night logs (log of the work, tried ideas and why they were either included or discarded can be found here, just a byproduct of my work in general as it helps me keep track of and sometimes pick up old ideas that I may have a new outlook on down the line) (`NIGHT_LOG.md` in this folder, and `../gemma-tokenization/NIGHT_LOG.md` for Part B). 

Note: Modal means the reference kit running on Modal's B200 containers with the public Halo image.


# Part A. The main row, gemma4-26b-a4b-sft-ep2

## 1. Summary

I started with profiling and when I profiled the base step at 8k tokens, I noticed 42% of the GPU's busy time went to Gemma 4's 5 global attention layers.
Those layers have a head_dim of 512 and only 2 key and value (KV) heads for 16 query heads. When the attention scores are too large for Halo's matmul path, Halo sends the layers to SDPA's memory-efficient kernel. That kernel copies each KV head 8 times and ran at about 45 TFLOP/s on B200. I chose to target the clear inefficiency here.

I replaced that fallback with chunked matmul attention. The queries go through in chunks of 128 MiB of scores, each
chunk reads only the keys it can see, and the KV heads are never copied. The change is in one file,
`halo/models/attention/sdpa_flex_sliding.py`. It adds no config key and no dependency. Its numerical error is at or
below SDPA's.

Why chunked attention only runs past the budget:

I checked whether the chunked path should also replace the plain matmul path under the budget. It should not:

- Under the budget, the alternative is a plain matmul, not memory-efficient SDPA. The full score tensor
  fits in 2 GiB, so one big matmul does the whole layer. Chunking has nothing to save there.
- The speed result is mixed - In `probe-matmul` (1x B200, one global layer, forward and backward, chunked
  time / matmul time), chunked was 34% slower at 1k x 8, 5% faster at 2k x 4 and over 16% faster at 4k x 1. At small
  shapes the chunks only add kernel launches and smaller GEMMs. The best case, 4k x 1 with no mask, saves about 1.2 ms a layer, about 1.6% of the step over 5 layers, which will likely just end up inside that point's noise margin, this combined with another small optimization at this point could very likely cross it consistently.
- It is less accurate - Under the budget, the chunked path's dq and dk error is 2.1x the matmul path's.
- These points already pass every kit check - Changing their numerics for a small gain risks going outside loss_band. My
  later run final-sft-b1 failed loss_band and loss_mean for exactly this kind of change (section 8).
- Past the budget the trade is different - There the alternative is memory-efficient SDPA. Chunked is much
  faster than that kernel, and its error is at or below SDPA's. So the threshold stays at the budget.

Final run `final-sft-c1c` (base `db5cca3f`, head `00a6497d`, 3 interleaved repeats per side, all points of the row):
**gain 1.0766 (+7.66%)**, from 10,042.5 to 10,811.6 tokens/s/GPU. The change only affects points past the budget,
and two of those are in the row: 4k x 2 at 1.211x and 8k x 1 at 1.384x. The other five points are within noise and
count as 1.0. At 2k x 1, for example, the step is host-bound, so attention was never the bottleneck there. Every kit
check passed on every repeat, and peak memory went down at both points the change touches.

## 2. Where the time went

Profile `sft-profile-1` on the base (2x B200, torch.profiler on every rank):
- **8k x 1.** The GPU was busy 77% of the step. 42% of that busy time was the 5 global layers in SDPA's
  memory-efficient kernel: 305 ms of backward per profiled step.
- **Why that kernel.** Gemma 4's global layers have head_dim 512, 16 query heads and 2 KV heads. Halo's flex-sliding
  path sends them to a plain matmul when the fp32 score tensor fits a budget (batch x 16 x seq² x 6 bytes ≤ 2 GiB).
  Past it, they go to memory-efficient SDPA, which repeats the KV heads 8 times and ran at about 45 TFLOP/s here.
- **Which points pass the budget.** 4k at batch 2 or more, and 8k and longer at any batch, which covers the row's 4k x 2
  and 8k x 1.
- **2k x 1.** The step is host-bound: 292 ms of plain step time against about 210 ms of GPU work. Attention is not
  the lever there.

## 3. The change

Past the budget, a causal call with no mask, or with one mask grid per batch row, runs `_chunked_causal_attention`:
- The queries are split into chunks whose fp32 scores take 128 MiB (`CHUNKED_SCORE_BYTES`). Each chunk reads only
  the keys its causal window allows.
- **Forward.** The scores come from a 16-bit GEMM into fp32. The weights are taken relative to each row's peak
  (`exp(s - max)`), the value GEMM runs on them, and the output is divided by the row's sum at fp32 width. The
  log-sum-exp (peak + log sum) is saved.
- **Backward.** In closed form, it recomputes each chunk's weights from the saved log-sum-exp. Nothing the size of
  the scores is kept between forward and backward (a test checks what is saved).
- **Padding.** A padded query that allows no key attends nothing: its output and every gradient through it are zero.
  It never keeps the dtype minimum as its log-sum-exp, a bug the first version had.
- **Where it runs.** Only on global layers past the budget. Calls under the budget and the sliding layers take the
  same paths as before.

Commits: `cba1689c`, `b727f773`, `57513df8`, `d851f949`, `d0ef9435`, merged with the Part B head in `00a6497d`.
`git diff` against the Part B head touches only `halo/models/attention/sdpa_flex_sliding.py` (+178/-6), its two test
files and one docs page.

## 4. Accuracy

The change alters numerics, so it was checked three ways.

**Op level** (`chunk_probe.py`, 1x B200, Gemma 4's global shape; error against an fp64 reference, as a multiple of
memory-efficient SDPA's error; SDPA's output error was 1.36e-3):

| version | output | dq | dk | dv |
|---|---|---|---|---|
| first version (probabilities rounded to bf16 before the value GEMM) | 1.25x | 1.16x | 1.12x | 0.77x |
| final (peak-relative weights, normalized after the value GEMM, 128 MiB chunks) | 1.01x | 0.97x | 0.93x | 0.77x |

The root cause of the first version's error was rounding the normalized probabilities to bf16. Normalizing after
the value GEMM removed it at no speed cost. A GPU test now holds the chunked path within 1.1x of SDPA's error against
fp64.

**Kit checks.** finite_loss, batch_digests, order, data, step1_loss, loss_band and loss_mean passed on every repeat
of every point.

**Against an fp32 reference over every step** (4k x 2; one launch with the global attention in full fp32,
`diag-fp32-4k2`, on the same batches as the screen `screen-c1s2b`; 3 repeats a side). Mean |loss − fp32| over the
25 logged steps:

| steps | base | head | spread between base repeats |
|---|---|---|---|
| all 25 | 0.0216 | 0.0218 | 0.0237 |
| 6-25 (the measured window) | 0.0163 | 0.0144 | 0.0171 |

The head sits as near fp32 as the base, well inside the spread between base repeats. At step 1 alone the head is
0.070% above the fp32 loss and the base 0.044% below it, inside bf16 noise, so the comparison runs over all
steps. The step-1 gradient norm is not used: with fp32 global attention it moved about 3x, so at this point it
does not measure accuracy.

## 5. Why the threshold sits where it does

`matmul_probe.py` (1x B200, run `probe-matmul`) set the chunked path against the plain matmul path at the row's shapes
under the budget, as one global layer's forward and backward:

| shape | chunked / matmul time, no mask | chunked / matmul time, padding mask | chunked / matmul dq, dk error |
|---|---|---|---|
| 1k x 8 | 1.343 | 1.478 | 2.1x |
| 2k x 4 | 0.949 | 1.075 | 2.1x |
| 4k x 1 | 0.837 | 1.113 | 2.1x |

Section 1 explains why these results keep the threshold at the budget.

## 6. Memory

- **Transient.** With 128 MiB chunks the transient is 0.76 / 0.89 GiB (8k x 1 / 4k x 2) against SDPA's 1.05 /
  1.11 GiB, and the probe saw no growth in reserved memory.
- In the final run, peak allocated, base / head: 151.72 / 151.28 GiB at 4k x 2 and 151.64 / 151.15 at 8k x 1.
  Peak reserved: 165.4 / 165.0 and 165.9 / 165.1.
- **Max batch.** The kit searches it on the base and measures the head at the same batch. The head never ran out of
  memory.
- **16k and 32k.** These fit on neither side on 2x B200. On a GPU where they do fit, such as B300, the chunked path
  runs there too.
  - A chunk holds about 128 MiB of scores, but never less than one 128-query tile. At 16k one tile is about 128 MiB.
    At 32k it is about 256 MiB, so past 16k the transient grows linearly with length, never quadratically.
  - No run here measured those points. Whether the head's peak stays at or below the base's there is argued, not
    shown.

## 7. Result (final run `final-sft-c1c`)

Base `db5cca3f`, head `00a6497d`, 2x B200 on Modal, 3 interleaved repeats a side, 25 steps, one discarded warm-up per
side, seed 42.

| point | base tokens/s/GPU | head tokens/s/GPU | speedup (kit) | noise margin |
|---|---|---|---|---|
| 1k x 1 | 4,404.6 | 4,389.3 | 1.000 (within noise) | 2.4% |
| 1k x 8 (largest batch) | 13,665.0 | 13,742.3 | 1.000 (within noise) | 2.3% |
| 2k x 1 | 8,386.7 | 8,197.8 | 1.000 (within noise) | 2.8% |
| 2k x 4 (largest batch) | 15,193.2 | 15,197.4 | 1.000 (within noise) | 1.4% |
| 4k x 1 | 11,304.2 | 11,371.9 | 1.000 (within noise) | 3.1% |
| 4k x 2 (largest batch) | 12,116.2 | 14,674.1 | **1.211** | 1.1% |
| 8k x 1 (= largest batch) | 9,807.1 | 13,573.2 | **1.384** | 1.6% |
| 16k, 32k | does not fit | does not fit | – | – |

The gain is 1.0766: the geometric mean over the 7 points that fit. The 5 points that take the old path sit within
noise. At 2k x 1 the head's raw rate is 2.3% lower, inside the 2.8% noise margin, and the head runs the same code
there.

## 8. Ideas measured and not kept

None of these is in the submitted head (`final/sft-c1`) or in the submitted result (`final-sft-c1c`). Each number
names its run. Two kinds of run appear:
- **`compare.py run`** (screen-c1s2b, final-sft-b1): the kit's own comparison, with its loss checks.
- **Measure-only chains** (chain-b1, chain-b2, chain-b3): interleaved `compare.py measure` launches, 3 a step,
  compared by this folder's `chain_report.py` with the kit's noise margin. The kit's loss checks (loss_band,
  loss_mean) do not run on them.

In each chain, a step is measured against the step before it, so a later step carries every earlier change:

| chain | steps, in order |
|---|---|
| chain-b1 | `ec13f019` (C1, the submitted code) → `e6214c94` (+ A1) → `adc4c56d` (+ RoPE + router) → `ae666694` (+ #6) |
| chain-b2 | `adc4c56d` (C1 + A1 + RoPE + router) → `90ccff48` (+ #5) |
| chain-b3 | `adc4c56d` (C1 + A1 + RoPE + router) → `2b09db84` (+ batched FlexAttention) |

The speedups below are a step's median against the one before it, with the noise margin in brackets.

### Small host costs, from probes and screen-c1s2b

| idea | what was measured, and where | decision |
|---|---|---|
| S2: read the router aux-loss coefficient once, not by walking 1,468 modules each step | 6.8 ms a call in a host probe (meta device). In screen-c1s2b (`compare.py run`, head `7b5404ba` = C1 + S2 against `db5cca3f`), C1 does not run at 1k x 1 and 2k x 1, so those two points measure S2 alone: +2.1% raw (margin 11.3%) and +1.1% raw (2.4%), both within noise, every kit check passed | dropped |
| S3: skip the checkpointing wrapper when checkpointing is off | 6 µs a forward in a host probe | dropped |
| F1: remove "25 host syncs" in the flex path | probe-guard (1x B200): they are a Dynamo guard on a CPU tensor, not GPU syncs | dropped, a misread profile |
| S1, S4, S5, S6 (small host costs, all in sensitive paths) | not built. Each is smaller than the noise margins at the small points in screen-c1s2b (2.4% at 2k x 1, 11.3% at 1k x 1) | closed |
| C1 below the budget | probe-matmul (1x B200, one global layer, chunked / matmul time, no mask): 1.343 at 1k x 8, 0.949 at 2k x 4, 0.837 at 4k x 1; the chunked path's dq and dk error is 2.1x the matmul path's (section 5) | threshold kept at the budget |

### Attention, RoPE, router and optimizer changes, from the chains

| idea | 1k x 8 | 2k x 1 | 4k x 1 | 8k x 1 | numerics | decision |
|---|---|---|---|---|---|---|
| A1: masked rows within the window on FlexAttention (chain-b1, step 2 against C1) | 0.996 (2.8%) | 0.978 (12.7%) | 1.021 (9.7%) | 1.000 (1.0%) | at 1k x 8: step-1 loss +0.11%, step-2 loss median 2.421 → 2.280 (each of the 3 repeats moved), step-1 gradient norm 598 → 431 | not kept |
| RoPE on one fused kernel, and the router's per-expert scale with an fp32 backward (chain-b1, step 3 against A1) | 1.030 (7.7%) | 1.046 (8.1%) | 1.028 (6.3%) | **1.066 (1.3%)** | step-1 loss moved 0.06% to 0.26%. At 4k x 1, step-2 loss median 1.855 → 1.980 and step-1 gradient norm 291 → 836 | not kept |
| #6: the expert-gradient divide folded into AdamWBF16's scale (chain-b1, step 4 against RoPE + router) | 1.002 (8.5%) | 0.977 (3.9%) | 1.012 (3.7%) | 0.995 (3.1%) | step-1 loss identical to the step before; its identity test (gradient norm, parameters, moments) bitwise | dropped: no gain, sensitive path |
| #5: the matmul global path's scale, mask and softmax in one Triton launch (chain-b2) | 1.048 (10.3%) | 0.990 (1.2%) | 1.052 (6.2%) | 0.992 (3.1%), path not taken | step-1 loss +0.14% to +0.33% at the three points where it runs | not kept |

### Liger cross-entropy with the softcap in its kernel (#3)

On bf16 logits. Not built and not measured. That kernel writes its gradient into its input, and with the softcap
moved inside it, the logits the metrics read would be the pre-softcap ones, so the entropy metric would change.

### One FlexAttention call per layer for the whole batch (H1)

It applies to rows longer than the window, which were already on FlexAttention. The call replaces a loop of one
compiled call per row.
- **Exactness:** a GPU test gives each row's output, dq, dk and dv bit for bit as that row run alone
  (`test_one_batched_call_matches_each_row_alone`; a separate check at the row's shapes, head_dim 256 and window
  1,024, matched too).
- **Speed (chain-b3):** 2k x 4 1.086, margin 4.1%, outside noise. 4k x 2: 1.021 (3.2%), within noise. chain-b3
  ran on top of `adc4c56d` (C1 + A1 + RoPE + router), not on the submitted code. The same chain gave 1.254 (3.6%) at
  1k x 8, but rows of 1,024 tokens reach FlexAttention only through A1, so that point is outside H1.
- **Kit checks:** chain-b3 is a measure-only chain, so the kit's loss checks did not run at 2k x 4. What it shows:
  the same batches, the same step-1 loss (7.024626) on both sides, and step-2 losses that overlap (base 2.052 /
  2.048 / 2.045, head 2.050 / 2.045 / 2.043).
- **Not in the submission:** H1 alone, on `final/sft-c1` without A1, RoPE and the router, was not built. It was not
  run as a final, for budget and time, so it is not part of the submitted result.

### final-sft-b1 (`compare.py run`, kit defaults)

Base `db5cca3f`, head `93003b0e` = C1 + A1 + RoPE + router + batched FlexAttention.
- **Speed:** gain 1.145 (+14.5%), 5 of 7 points outside noise.
- **Kit verdict, fail:** loss_band failed at 1k x 1, 1k x 8, 4k x 1 and 4k x 2, and loss_mean failed at 1k x 1 and
  8k x 1. step1_loss passed everywhere. At 1k x 1, 1k x 8 and 4k x 1 every head repeat left the band at step 2, and
  at 4k x 2 one repeat left it at step 3, so the first updates changed. chain-b1's step-2 losses and gradient norms
  tie that to A1 at 1k x 8 and to RoPE + router at 4k x 1 and 8k x 1. chain-b1 did not run 1k x 1 or 4k x 2, so
  those two points are not attributed to one change.
- **Not submitted:** the manifest keeps `final-sft-c1c`.
- **Lesson:** a kernel or numerics change has to be bit-exact with the code it replaces, and every screen should run
  `compare.py run`, so the kit's loss checks see the whole loss curve.

Reports: `results/chain-b1-report.md`, `results/chain-b2-report.md`, `results/chain-b3/chain_report.txt`,
`results/final-sft-b1/`. The night log has the jobs, their costs, and the per-step losses.

## 9. Correctness

- **Tests** (the gate of the final head, run on Modal before the final run):
  - ruff;
  - 318 CPU tests passed on a CPU container. 11 skipped because a release tokenizer was not in the HF cache; their
    code is unchanged from the Part B head.
  - The GPU tests `test_flex_masked_layers.py` and `test_sdpa_flex_sliding.py` passed.
- **New tests:**
  - an exact fp64 match against masked softmax over several chunks;
  - a query with no allowed key attending nothing;
  - the chunk spans;
  - packed and unmasked Gemma 4 globals against SDPA and fp64;
  - nothing score-sized saved for backward.

# Part B. The extra rows, data processing and tokenization

The branch also carries eight changes to Halo's tokenize stage, with bit-identical output. They are unchanged here:
`git diff final/e-plus-i final/sft-c1 -- halo` touches only the attention file above. Final run `final-eplusi-2`
(base `db5cca3f`, 5 repeats, CPU only, 16 pinned workers):

| row | gain |
|---|---|
| gemma4-26b-a4b-data-processing-cpu16 | 2.309x (2,530.0 → 5,842.5 rows/s) |
| gemma4-26b-a4b-tokenization-cpu16 | 2.565x |
| gpt-oss and Qwen3 rows | 1.834x to 2.138x |

Every row is outside noise, and every kit check passed. The changes, their measurements and the ideas that failed
are in [WRITEUP_v6.md](../gemma-tokenization/WRITEUP_v6.md):
- an Arrow rejection filter;
- a C pickler for map callables;
- fork-inherited callables;
- the map split by text;
- one backend call per batch;
- rejected rows left out inside the map;
- an Arrow-table map output;
- Gemma 4's literal normalizer as `str.replace`.

# Common sections

## 10. Reused work and sources

- **C1** is written from the standard softmax-attention algebra: peak subtraction, log-sum-exp, and the closed-form
  backward dS = P ∘ (dP − rowsum(dO ∘ O)). It uses Halo's own `bmm_fp32`. No third-party code.
- **Part B:** see WRITEUP_v6.md, section 9 (cloudpickle's idea of `reducer_override` with the C pickler; no code
  used).

## 11. Platforms used

- **Modal, SFT main row.** 2x B200 GPU containers from the public Halo image ran the profiles, the op-level probes,
  the screens and the full-row final run. The test gates ran on CPU containers for the CPU tests and on 1x B200 for
  the GPU tests. About $74 in all. The job is `modal_sft.py` in this folder.
- **Modal, Part B.** 18 CPU-container runs (32 CPUs, 64 GiB), $26.98, with the job in
  `../gemma-tokenization/modal_bench.py`.

## 12. How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 8192x1
```

- **One point.** Run it on 2x B200 in a checkout of `base_commit` and in the final commit. The last line starts with
  `REFERENCE_RESULT`. From an empty scratch root and HF cache it took 201 s on Modal (`run.minutes` 3.4), including
  the 52 GB model download and the 8k data build. Caveat: the kernel compile caches in that container were
  already warm from the final run, so a first launch in a fresh container may take longer. A measure in a new
  container is planned for the next GPU job.
- **The whole row.** `python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-sft-ep2 --base db5cca3f`
  measures it, and `compare.py report` prints the manifest's block.
- **Results.** The final run's `result.json` and `report.txt` are in `results/final-sft-c1c/`.

## 13. Limits and next steps

- **Where it helps.** Only where a global layer passes the matmul budget. On 2x B200 that is 2 of the 7 fitting
  points; 1k, 2k and 4k x 1 are unchanged.
- **16k and 32k** were not measured on either side.
- **Host-bound small points.** At 2k x 1 the step is bound by the host, and the noise there is larger than any
  single host cost found, so small host fixes could not pass the keep rule.
- **Next.** Profile the largest-batch points at 1k, 2k and 4k, which were never profiled.
