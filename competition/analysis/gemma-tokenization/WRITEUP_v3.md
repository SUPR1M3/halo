# Faster Gemma 4 tokenization in Halo's bake (writeup draft, version 3)

Team lead: @SUPR1M3

Draft: not submitted, not published.

Every number comes from a `compare.py report` or from [NIGHT_LOG.md](NIGHT_LOG.md). Each one names its run, its
commits, its repeats and its spread. A number measured in a single launch says "one launch". "Modal" means the
reference kit on Linux. "Local" means [stage_mp.py](stage_mp.py), a copy of the row's tokenize stage, on an 8-core
Apple M2. Only Modal numbers decide: the Mac disagreed with Linux three times (section 5).

## 1. Summary

opt-gemma, tokenization. Two changes to Halo's tokenize stage, with bit-identical output. Final numbers: TO BE FILLED FROM THE FINAL RUN.
- Arrow rejection filter: read Arrow batches to drop rejected rows, not one Python list per row.
- C pickler for map callables: pickle the captured tokenizer with the C pickler and the rest with dill.
Measured so far on Modal (run 4): 1.367x on `gemma4-26b-a4b-tokenization-cpu16`, and 1.21x to 1.35x on four other rows.

## 2. How the stage works, and where the time went

The row times Halo's tokenize stage. It loads the tokenizer and the 100,000-row FineWeb-Edu sample. Then
`tokenize_dataset` (`halo/data/preprocessed/tokenization.py`) runs a `datasets` map over 16 pinned workers. The map
calls the tokenizer once per row. A filter then drops rejected rows.

On the base commit the workers are idle much of the time. compare.py reports 0.60 CPU-seconds per pinned CPU and
second (run 2, base median of 5). One launch of attempt 3 (base-1, base `db5cca3f`) shows where its 35.6 s clock went.
Its log timestamps give this split:

| part (one launch) | seconds | who works |
|---|---|---|
| tokenizer load | 1.95 | main process |
| sample load | 1.31 | main process |
| Halo's map cache key | 1.07 | main process |
| map (tokenize) | 26.0 | 16 workers, after a serial start |
| filter (rejected rows) | 5.3 | 16 workers, in Python |

The cache key parses and re-dumps the 30 MB tokenizer JSON to hash it. That launch used 349 CPU-s, or 0.61 per pinned
CPU and second.

A per-worker trace of one local launch (stock, 8 workers, map 31.8 s, filter 7.9 s) shows three losses:
1. Serial start. Every worker starts 4.6 s after the map begins. First the main process pickles the row callable and
   its tokenizer with dill's pure-Python pickler. That took 2.5 s in one measurement. The tokenizer keeps its 514,906
   merges and 262,144 vocabulary entries as Python objects, beside the Rust backend. Then `datasets` hashes the payload
   for the fingerprint, and only then does the pool start.
2. Map tail. The contiguous shards end at different times. Workers sat idle 0.3 to 2.6 s at the end (mean 1.5 s).
3. Python filter. `is_valid_example` runs once per row. So `datasets` turns every row's `input_ids` and
   `attention_mask` into Python lists, about 100 M tokens, to read one length and one mask per row.

These come from the Mac. A traced Linux run is planned before conclusions are drawn from them.

## 3. The two changes

Lines of code are the added and removed lines of each commit, from `git show --numstat`.

### 3.1 Arrow rejection filter (commit `ec929399`)

What it does. `filter_rejected_rows` in [coordinated_map.py](../../../halo/data/pipeline/coordinated_map.py) runs the
same coordinated filter with `batched=True` on an Arrow-formatted dataset. It decides with `valid_token_rows` in
[rejected_rows.py](../../../halo/data/pipeline/rejected_rows.py), built on pyarrow's list kernels. Both callers use it:
`tokenize_dataset` and `coordinated_map_and_filter`, the runtime tokenization of SFT, DPO and other runs.

Why ids cannot change. The filter only selects rows; it writes no token. `valid_token_rows` keeps exactly the rows
`is_valid_example` keeps. Null or empty `input_ids` are dropped. A null mask keeps the row. A mask keeps the row only
if it holds a non-zero value. Other column types keep the Python predicate, for example GRPO's `prompt`. So does a
dataset that is already formatted. The dataset comes back unformatted, with Halo's cache-key stamp.

Tests. [test_arrow_rejection_filter.py](../../../tests/cpu/data/test_arrow_rejection_filter.py) compares both
predicates on 12 edge rows and 3,000 random rows. It covers 4 mask types, both list types, sliced and multi-chunk
batches, and `filter_rejected_rows` against the Python filter at 1 and 2 workers. 15 of 15 pass in the image (Modal
runs 2 and 4).

Gain. Modal run 4 ablation, tokenization row, 5 repeats: base `a19a598e` (the head without this commit) 3,117,661
tokens/s median, spread 15.0%; head 3,626,168, spread 15.2%. The medians differ by 16.3% and the ranges do not overlap
(base maximum 3,373,908, head minimum 3,485,984), but compare.py rates the point within noise: its noise margin was
17.2%, set by the base's spread. On the gpt-oss and Qwen3 rows this filter is the only change that does anything, and
those rows gained 1.21x to 1.26x outside noise (section 4). Locally, 8 workers, 5 pairs: +22.7%, spreads 2.3% and
2.5%; the filter fell from 8.20 s to 0.23 s.

Lines: halo +69 -13, tests +126, docs +5.

### 3.2 C pickler for map callables (commit `03c9c0dc`)

What it does. Halo already pickles a multi-worker map's callable once per map (`_PickledOnceCallable`). The new
`pickle_map_callable` in [map_callable_pickler.py](../../../halo/data/pipeline/map_callable_pickler.py) keeps dill for
the callable. Each captured object goes to the C pickler through `reducer_override`, when the C pickler takes it
whole. Builtin values, containers, functions, classes and dill's helpers stay with dill. So does any object whose C
pickle names `__main__`, because a spawned worker may not have it.

Why ids cannot change. Workers rebuild the same objects from a different byte stream. Halo's cache key is taken from
the bare callable before it is wrapped, so it does not change either.

Tests. [test_map_callable_pickler.py](../../../tests/cpu/data/test_map_callable_pickler.py) covers the round trip, a
capture the C pickler takes, a capture reached twice, a capture the C pickler refuses, and a `__main__` function. The
last test fails if the guard is removed. One test runs two launches with different hash seeds and checks that the
Gemma 4 tokenizer pickles to the same bytes and the map gets the same `datasets` fingerprint. 6 of 6 pass in the image
(Modal runs 3 and 4).

Gain. Modal run 3 is an ablation on the tokenization row with 5 repeats. Base `0043924a` is the head with this commit
reverted: 3,146,225 tokens/s median, spread 12.7%. Head `2131ee75`: 3,863,755, spread 10.5%: 1.228x, outside
noise, and the ranges do not overlap. The head saves 6.1 s per launch. Locally the gain was only +5.3% (8 workers, 5
pairs, spreads 3.1% and 5.9%).

Lines: halo +49 -2, tests +137, docs +5 -1.

### 3.3 Together, on Modal

Run 4 measured the head that still held the literal normalizer (`b052d007`, section 5) against base `db5cca3f`. Each
side ran 5 interleaved repeats after one discarded warm-up, with 16 workers pinned to CPUs 0-15:

| row | base median (spread) | head median (spread) | speedup |
|---|---|---|---|
| gemma4-26b-a4b-tokenization-cpu16 (text-tokens/s) | 2,842,239 (0.7%) | 3,886,458 (3.8%) | 1.367 |
| gemma4-26b-a4b-data-processing-cpu16 (rows/s) | 2,611.9 (4.7%) | 3,535.1 (4.5%) | 1.353 |

Both outside noise. The current code, without the normalizer, is identical to `008734a6`, the base of run 4's
normalizer ablation. That compare run, in the same container, measured it at 3,905,731 tokens/s median (spread 5.1%)
against 3,922,872 with the normalizer. Its ratio to the Gemma base above is about 1.37x; that ratio crosses two
compare runs, so it is an indication, not a verdict. The final run measures the current code directly.

In total the two changes add 118 and remove 15 lines in 4 files under `halo/`, add 263 lines of tests, and add 10
and remove 1 line of docs.

## 4. The same changes on other models (Modal run 4)

Every `*-tokenization-cpu16` and `*-data-processing-cpu16` row runs the same config and sample; only the tokenizer
differs ([modularity notes](../modularity/NOTES.md)). Base `db5cca3f`, head `b052d007`, 5 repeats per side:

| row | base median (spread) | head median (spread) | speedup |
|---|---|---|---|
| gpt-oss-20b-tokenization-cpu16 (text-tokens/s) | 3,192,751 (4.6%) | 4,023,936 (7.6%) | 1.260 |
| qwen3-4b-tokenization-cpu16 (text-tokens/s) | 3,032,376 (8.0%) | 3,694,228 (6.9%) | 1.218 |
| qwen3-4b-data-processing-cpu16 (rows/s) | 2,576.7 (4.3%) | 3,112.9 (11.9%) | 1.208 |

All three are outside noise, with every kit check passed. gpt-oss's tokenizer pickles in 0.11 s either way, so its
gain is the filter alone. Qwen3's tokenizer keeps its merges in Python (dill 1.03 s, C 0.10 s, one measurement each),
so it also gains from the pickler. The other five models' tokenizers pickle in 0.06 to 0.16 s; only the filter would
reach them. They were not measured on Modal.

## 5. Failed ideas, and the Mac against Linux

The exact word split. Gemma 4's `tokenizer.json` turns `" "` into `"▁"` before a `Split(" ")` pre-tokenizer, so the
split never fires and each document reaches BPE as one word. We split on `▁` runs, `(?<![>▁])▁+`, with cut points
read off the vocabulary so that no merge crosses a cut. The ids stayed identical on all 100,000 documents. On one
thread it was 1.15x (5 interleaved runs) and 1.22x (median of 3). On Modal attempt 3 (base `db5cca3f`, head
`a2b214a0`, 5 repeats, twice) it gave 0.931 within noise, then 0.903: a 9.7% slowdown outside noise. We reverted it
(`856e2be6`).

The literal normalizer. Gemma 4's normalizer is only `Replace(" ", "▁")`. We ran it as Python `str.replace` and
switched the Rust normalizer off, which kept the ids identical (0 mismatches on 12,000 fuzz strings and all 100,000
documents). Locally it gave +6.3% (4 workers, 5 pairs, spread 0.7% each side). On Modal run 4 the head without it
(`008734a6`) and with it differed by +0.4%, inside a 7.0% noise margin. We reverted it (`5ad7025a`).

Three times the Mac and Linux disagreed:

| change | Mac | Linux (Modal) |
|---|---|---|
| word split | faster, +11.6% median, within noise | 0.903, slower, outside noise |
| C pickler | +5.3%, at the edge of noise | 1.228, outside noise |
| literal normalizer | +6.3%, outside noise | +0.4%, within noise |

We do not know why. Only the kit on Linux decides.

## 6. The map fingerprint

`datasets` fingerprints a map's output from the pickle of its callable. On the Mac only, two launches of the base code
on the same sample gave different map fingerprints (`59695d774c9b4c2e` and `d519f235eeebb96e`,
[fingerprint_check.py](fingerprint_check.py)). On Linux this did not reproduce. Modal run 4 ran
[fingerprint_launches.py](fingerprint_launches.py) on both sides: two launches with `PYTHONHASHSEED` 1 and 2, a
`coordinated_map` at 2 workers. The base gave `019e83e192a6ffd3` both times and the head `9147b2fc003e2823` both
times. So on Linux both are stable, and the C pickler is not needed for a stable fingerprint there. Its in-image test
still checks that the head stays stable.

## 7. Correctness

- Kit checks: inputs, batch digests, cold launches and whole launch passed on every repeat of every Modal run.
- Fuzz and edge-case tests: section 3.
- Ruff: the repo's pinned 0.9.10 ran in the image. All checks passed and 2,395 files were formatted (runs 2, 3 and 4).
- In-image tests, run 4: arrow_rejection_filter 15/15, map_callable_pickler 6/6, rejection_sentinels 13/13,
  preprocessing 30 passed and 10 skipped, test_conventions 16/16, import_layering 16/16.
- map_callable_pickling: 17/19 in runs 2 and 4. Its 2 multi-rank gloo tests stop on Modal's port range
  (`ip_local_port_range starts at 16000`), which also stopped the base's own tests in attempt 3.

## 8. Modularity

- The Arrow filter does not depend on the model. Every token-id rejection filter in Halo goes through it, in bakes of
  every mode and in runtime tokenization. On Modal it carried the gpt-oss row alone (1.260x).
- The C pickler does not depend on the model. It serves every multi-worker coordinated map or filter. Its gain grows
  with the Python state a captured object holds: large for Gemma 4 and Qwen3, nothing for the six tokenizers that load
  as `TokenizersBackend`.

## 9. Reused work and sources

- The filter uses pyarrow's list kernels `list_value_length`, `list_flatten` and `list_parent_indices`
  ([pyarrow.compute](https://arrow.apache.org/docs/python/api/compute.html)).
- `Pickler.reducer_override` is a standard library hook, added in Python 3.8
  ([pickle docs](https://docs.python.org/3/library/pickle.html#pickle.Pickler.reducer_override)). The idea of using it
  to bring the C pickler into a pickler of functions comes from
  [cloudpickle](https://github.com/cloudpipe/cloudpickle/blob/master/cloudpickle/cloudpickle.py). cloudpickle subclasses
  the C `pickle.Pickler` and uses `reducer_override` for functions and classes. We do the reverse: dill keeps the
  functions, and `reducer_override` hands captured objects to the C pickler. No cloudpickle code is used.
- The HF datasets guide says that tabular formats, Arrow among them, "enable faster data processing in map() or
  filter()" ([Process](https://huggingface.co/docs/datasets/process)).
- Our own work: the stage analysis, the two changes with their dispatch and guards, the tests, the local harnesses and
  the Modal job.
- Data and models, all fixed by the rows: the FineWeb-Edu sample (`HuggingFaceFW/fineweb-edu`, revision `87f09149`,
  `sample/10BT/000_00000.parquet`, 100,000 rows) and the tokenizers of `google/gemma-4-26B-A4B-it` (`4d7ae498`),
  `openai/gpt-oss-20b` (`6cee5e81`) and `Qwen/Qwen3-4B-Instruct-2507` (`cdbee75f`).

## 10. Platforms used

- Modal ran every kit measurement on CPU containers with 32 CPUs and 64 GiB, from the public image
  `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. The runs cost, from Modal's billing reports: attempt 1 $0.0014 (a
  crash loop), attempt 2 $1.19 (lost when the client slept), attempt 3 $2.56 (rerun after a preemption), night run 1
  $0.21 (cancelled when the Mac slept), run 2 $1.20, run 3 $0.58 and run 4 $4.04, $9.78 in all. The month's metered
  total is $10.08 with charges not tied to a run. All of it was paid from credits. The job is [modal_bench.py](modal_bench.py). It is deployed and spawned, and it resumes from its status file.
- Claude Code (Claude Opus 5.5) was the coding agent. A second session reviewed the work.
- An Apple M2 ran the local analysis and the local A/B tests.

## 11. Limits and next steps

- The workers are still idle part of the time: 0.65 CPU-seconds per pinned CPU and second on the head (run 2, median).
  A traced Linux run will show when and why.
- Next ideas: fuse the filter into the map, let forked workers inherit the tokenizer, shorten the map tail, and the
  serial loads and cache key inside the clock.
- Not measured on Modal: the other five models' rows, chat-mode bakes and gigatoken.
- Official numbers for the final commit: TO BE FILLED FROM THE FINAL RUN.
