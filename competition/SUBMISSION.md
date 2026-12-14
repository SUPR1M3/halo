# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

<!-- Version 9, submitted for final review (final_review: true). The result comes from the final run's
compare.py report (run final-sft-c1c); the writeup is competition/analysis/gemma-sft/WRITEUP_v7.md, published as the
Space below. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): gemma4-26b-a4b-sft-ep2
- Best-use tracks: modal
- Team lead: @SUPR1M3
- Branch of the public fork that holds the final code: submission/opt-gemma
- Writeup: https://huggingface.co/spaces/SUPR1M3/halo-opt-gemma
- Trajectories: https://huggingface.co/datasets/SUPR1M3/halo-opt-gemma-trajectories
- Final review: requested (final_review: true)

## What changed and why

Gemma 4's global attention layers have head_dim 512, 16 query heads and 2 KV heads. Halo's flex-sliding attention
runs them as a plain matmul while the fp32 scores fit a budget (batch x 16 heads x seq^2 x 6 bytes up to 2 GiB). Past
that budget it fell back to SDPA's memory-efficient kernel, which is slow at head_dim 512. At 8k x 1 that kernel took
about 42% of the GPU's busy time.

Those layers now run chunked matmul attention (`halo/models/attention/sdpa_flex_sliding.py`):
- query chunks of 128 MiB of fp32 scores;
- weights taken relative to each row's peak and normalized after the value GEMM;
- the log-sum-exp kept for a closed-form backward that recomputes each chunk's weights.

Against an fp64 reference its error is at or below SDPA's: output 1.01x, dq 0.97x, dk 0.93x, dv 0.77x. Peak memory
falls at the points where it runs. It is the default path with no config key, and shorter rows run as before.
Method, accuracy checks and the ideas not kept: [WRITEUP_v7.md](analysis/gemma-sft/WRITEUP_v7.md).

## Result

On the main reference row gemma4-26b-a4b-sft-ep2, base db5cca3f2f529557a50dc9c76d116469dfbbdb32 against the final
head, 3 interleaved repeats per side on 2x B200:
- **Throughput:** 10042.5 tokens/s/GPU on the base and 10811.6 on the head, a gain of 1.0766 over the 7 points both
  sides fit.
- **Per point:** 4k at batch 2 is 1.211x and 8k at batch 1 is 1.384x, both outside noise. The other five points take
  the old path and sit within noise. 16k and 32k fit on neither side.
- **Checks:** finite_loss, batch_digests, order, data, step1_loss, loss_band and loss_mean passed on every repeat.

The block and its `result.json` come from the kit's `compare.py report`, unchanged.

The branch also carries the earlier data-processing work, unchanged here and listed as extra rows: on
gemma4-26b-a4b-data-processing-cpu16 it gains +130.9%. Its four other CPU rows are in `artifacts`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 8192x1
```

Run it on 2x B200 in a checkout of `base_commit` and in the final commit. The last line starts with
`REFERENCE_RESULT`. From an empty scratch root and HF cache, model download and data build included, it took 201 s
on Modal (`run.minutes` 3.4), with the container's kernel compile caches already warm from the final run, so a
first launch in a fresh container may take longer, as may a slower link to the Hub.

## What it builds on

No third-party code. The chunked attention uses the standard softmax algebra and Halo's own fp32-output matmul. The
data-processing work takes from [cloudpickle](https://github.com/cloudpipe/cloudpickle) the idea of pairing
`reducer_override` with the C pickler, as listed in `builds_on`.

## Limits

- It gains only where a global layer passes the matmul budget: on 2x B200, 4k at batch 2 and 8k. 1k, 2k and 4k at
  batch 1 are unchanged.
- 16k and 32k were not measured on either side. On a GPU where they fit, the chunked path runs there too. Its chunk
  holds about 128 MiB of scores and at least one 128-query tile.
- The step-1 loss differs from the base by about 0.1% at 4k x 2 and by 1e-4 at 8k x 1. Over 25 steps the loss sits
  as near an fp32 reference as the base does.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @SUPR1M3, 2026-12-02
