# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

<!-- DRAFT, version 4. Not submitted: final_review stays false and nothing is pushed to the public fork. The result
block comes from Modal run 6's compare.py report; the writeup is competition/analysis/gemma-tokenization/WRITEUP_v5.md. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): gemma4-26b-a4b-tokenization-cpu16
- Best-use tracks: modal
- Team lead: @SUPR1M3
- Branch of the public fork that holds the final code: submission/opt-gemma

## What changed and why

Halo's tokenize stage (`tokenize_dataset`) left its map workers idle for a large part of the clock. On Linux, before
any worker started, the main process pickled the captured tokenizer with dill's pure-Python pickler. It then sent each
worker a 25.5 MB copy to unpickle. Shards of equal rows ended at different times. The filter that drops rejected rows
turned every row's token ids into Python lists. There are four changes, all in `halo/data/pipeline/`, and none
changes an id or a batch digest. The rejection filter reads Arrow batches (`filter_rejected_rows`); a map's captured objects are
C-pickled (`pickle_map_callable`); a fork-started pool's workers look the callable up in a table they inherit instead
of unpickling it (`held_for_forked_workers`); and the tokenizing map is split into ranges of equal text, not rows
(`balance_by`). All four are model-agnostic and also speed up the gpt-oss and Qwen3 rows. Three ideas kept the ids
but are not in the head: an exact word split, slower on Linux; Gemma's literal normalizer as `str.replace`, within
noise on Linux; and dropping rejected rows inside the map, within noise on Linux. Method, measurements and the failed ideas:
[WRITEUP_v5.md](analysis/gemma-tokenization/WRITEUP_v5.md).

## Result

Reference row gemma4-26b-a4b-tokenization-cpu16, CPU only, 16 map workers on CPUs 0-15, a cold run of the whole sample
per launch, one discarded warm-up launch per side, 5 interleaved repeats per side, base
db5cca3f2f529557a50dc9c76d116469dfbbdb32: 2871499.9 text-tokens/s without the change, 5281284.3 with it, a gain of
1.8392 (+83.92%), outside noise, with the checks inputs, batch_digests, cold_launches and whole_launch passed on every
repeat. One point, the whole sample; no slowdown. The block and its `result.json` (in `artifacts`) come from the kit's
`compare.py report`, unchanged.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16
```

Run it in a checkout of `base_commit` and in the final commit, each with its own `--root`; the last line of both
starts with `REFERENCE_RESULT` and holds the same `batch_digests_sha256`. No GPU: the row runs on CPUs only, its map
workers pinned. Measured on Modal CPU containers from the public Halo image. Minutes per launch: TO BE FILLED FROM THE
FINAL RUN.

## What it builds on

No third-party code. The C pickler takes from [cloudpickle](https://github.com/cloudpipe/cloudpickle) the idea of
pairing `reducer_override` with the C pickler, as listed in `builds_on`. The filter uses pyarrow's list kernels.
Details and links are in the writeup, section 8.

## Limits

The workers are still idle for part of the clock; a traced Linux run will show when and why. The filter gains
wherever rejected rows are filtered; the pickler gains only where a captured object holds large Python tables (Gemma
4's and Qwen3's tokenizers). Chat-mode bakes, gigatoken and five of the eight models' CPU rows were not measured on
Linux.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @SUPR1M3, 2026-12-02
