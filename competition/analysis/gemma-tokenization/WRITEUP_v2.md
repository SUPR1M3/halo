<!-- Superseded by WRITEUP_v3.md. -->

# Faster Gemma 4 tokenization in Halo's bake (writeup draft, version 2)

Team lead: @SUPR1M3

This is a draft. It is not submitted and not published.

Every number comes from a `compare.py report` or from [NIGHT_LOG.md](NIGHT_LOG.md). Each one names its run, its
commits, its repeats and its spread. A number measured in a single launch says "one launch". "Modal" means the
reference kit on Linux. "Local" means [stage_mp.py](stage_mp.py), a copy of the row's tokenize stage, on an 8-core
Apple M2.

## 1. Summary

opt-gemma, tokenization. Modal run 2 (base `db5cca3f`, head `cc799a95`, 5 repeats): 1.409x on
`gemma4-26b-a4b-tokenization-cpu16` and 1.357x on the data-processing row. Output is bit-identical. Final: TO BE FILLED FROM THE FINAL RUN.
- Arrow rejection filter: read Arrow batches to drop rejected rows, not one Python list per row.
- C pickler for map callables: pickle the captured tokenizer with the C pickler and the rest with dill.
- Literal normalizer as `str.replace`: run Gemma's `" "` to `"▁"` normalizer in Python and switch the Rust one off.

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

## 3. The three changes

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
run 2).

Gain. Local, 8 workers, 1 warm-up and 5 interleaved pairs: 2,530,240 to 3,105,903 tokens/s median, +22.7%. The
spreads are 2.3% and 2.5%, and the ranges do not overlap. The filter fell from 8.20 s to 0.23 s. This change was not
measured alone on Modal.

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
last test fails if the guard is removed. One test runs two launches with different hash seeds. The Gemma 4 tokenizer
must pickle to the same bytes in both, and the map must get the same `datasets` fingerprint. 6 of 6 pass in the image
(Modal run 3).

Gain. Modal run 3 is an ablation on the tokenization row with 5 repeats. Base `0043924a` is the head with this commit
reverted: 3,146,225 tokens/s median, spread 12.7%. Head `2131ee75`: 3,863,755, spread 10.5%. That is 1.228x, outside
noise, and the ranges do not overlap. The head saves 6.1 s per launch. Locally the gain was only +5.3% (8 workers, 5
pairs, spreads 3.1% and 5.9%).

Lines: halo +49 -2, tests +137, docs +5 -1.

### 3.3 Literal normalizer as `str.replace` (commit `7cb54d36`)

What it does. Gemma 4's normalizer is only `Replace(" ", "▁")`. The Rust normalizer keeps an alignment for every
character it rewrites, and ids never read it. For text rows under the `hf` backend,
literal_normalizer.py (`literal_normalizer.py`, removed in 5ad7025a) switches the backend's normalizer off for the
map. The row processor applies the same replacement with `str.replace` before it encodes. The normalizer is restored
when the map ends, also after an error.

Why ids cannot change. It applies only to a literal-string `Replace`, or a `Sequence` of them. `str.replace` makes the
same left-to-right, non-overlapping replacement. It also requires that no added token holds a pattern or a
replacement, because the backend splits added tokens off the raw text before it normalizes. Gemma 4 has 24 added
tokens, and none holds a space or `▁`. Before the map, it encodes 5 probe texts both ways. On any difference it raises
and restores the normalizer. Chat rows and gigatoken keep the backend's normalizer.

Tests. test_literal_normalizer.py (removed in 5ad7025a) checks which
normalizers qualify (6 cases), which added tokens disqualify, the restore on exit and on error, and the probe refusal.
It checks ids on a small Gemma-like pipeline under 2,000 fuzz strings. On the real Gemma 4 tokenizer it checks
adversarial text and 12,000 random unicode strings, with 0 mismatches. 17 of 17 pass in the image (Modal run 2).
Locally the ids were identical on all 100,000 documents (sha 521eada2fffda9f8).

Gain. Local, 4 workers, 30 s cooldowns, 5 pairs, both sides with the other two changes: 2,793,317 to 2,969,794
tokens/s median, +6.3%. Each side's spread is 0.7%, and the ranges do not overlap. Worker CPU fell from 137.2 to
127.6 s. This change was not measured alone on Modal.

Lines: halo +102 -12, tests +222, docs +8 -1.

### 3.4 Together, on Modal (run 2)

Base `db5cca3f` against head `cc799a95`. Each side ran 5 interleaved repeats after one discarded warm-up. 16 workers
were pinned to CPUs 0-15.

| row | base median | head median | speedup | base range (spread) | head range (spread) |
|---|---|---|---|---|---|
| tokenization (text-tokens/s) | 2,663,353 | 3,751,526 | 1.409 | 2,562,934 - 2,861,119 (11.2%) | 3,348,340 - 3,803,068 (12.1%) |
| data processing (rows/s) | 2,520.8 | 3,420.0 | 1.357 | 2,429 - 2,634 (8.1%) | 3,367 - 3,489 (3.6%) |

compare.py rates both outside noise. The head saves 11.3 s per launch on the tokenization row and 10.4 s on the
data-processing row. In total the three changes add 220 and remove 27 lines in 6 files under `halo/`, add 485 lines of
tests, and change 18 lines of docs.

## 4. The exact word split, a failed idea

Why it looked good. Gemma 4's `tokenizer.json` turns `" "` into `"▁"` before a `Split(" ")` pre-tokenizer. So the split
never fires. Each document reaches BPE as one word, and the BPE word cache never hits. We added a split on `▁` runs,
`(?<![>▁])▁+`, with cut points read off the vocabulary so that no merge crosses a cut. The ids stayed identical: 0 of
100,000 documents differed. On one thread, per-row calls on 10,000 documents went from 11.16 to 9.69 CPU-s (1.15x, 5
interleaved runs). A second measurement gave 12.81 to 10.49 CPU-s (1.22x, median of 3).

Why it lost. Modal attempt 3 compared base `db5cca3f` with head `a2b214a0`, 5 repeats each, twice. Run 1 gave 0.931,
within noise. Run 2 gave 0.903, a 9.7% slowdown outside noise. Run 2's base range was 2,874,919 to 2,923,218 (1.7%)
and its head range 2,618,711 to 2,714,269 (3.6%). In one launch per side the map took 29.2 s with the split and 26.0 s
without. Locally the split won all 6 pairs (median +11.6%), but the spreads were 39% and 19%, so that was within noise.
We reverted it with a normal revert commit, `856e2be6`.

Lesson. The M2 and the Linux host disagree in sign and in size. The split was faster on the Mac and slower on Linux.
The C pickler gave +5.3% on the Mac and +22.8% on Linux. Only the kit on the target platform decides. We do not know
why the split loses on Linux.

## 5. The map fingerprint on the base code

`datasets` fingerprints a map's output from the pickle of its callable. On the base code that pickle comes from dill,
and dill's pickle of the Gemma 4 tokenizer is not deterministic. We ran two local launches on the same sample file
with the same input fingerprint, `ac9fd9beca352ea5`. They gave different map fingerprints, `59695d774c9b4c2e` and
`d519f235eeebb96e` ([fingerprint_check.py](fingerprint_check.py)). The C pickle of the tokenizer gave the same bytes in
4 launches. With the C pickler, the in-image test shows the same payload and the same map fingerprint across two
launches with different `PYTHONHASHSEED` values (Modal run 3). Halo's own cache keys never depended on this
fingerprint. But a later `datasets` operation that is not coordinated now finds its cache across launches. The base's
instability was shown only on the Mac.

## 6. Correctness

- Kit checks: inputs, batch digests, cold launches and whole launch passed on every repeat of every Modal run (attempt
  3, run 2 on both rows, run 3).
- Fuzz and adversarial tests: see section 3, with 0 mismatches.
- Ruff: the repo's pinned 0.9.10 ran in the image. All checks passed and 2,395 files were formatted (runs 2 and 3).
- In-image tests, run 2 (`cc799a95`): arrow_rejection_filter 15/15, literal_normalizer 17/17, rejection_sentinels
  13/13, preprocessing 30 passed and 10 skipped, test_conventions 16/16, import_layering 16/16.
- map_callable_pickling: 17/19. Its 2 multi-rank gloo tests stop on Modal's port range
  (`ip_local_port_range starts at 16000`), which also stopped the base's own tests in attempt 3.
- map_callable_pickler: 5/6 in run 2. The failing test had a bug in its own script, a `datasets` `Column` passed to
  `json.dumps`. The fix, `2131ee75`, passed 6/6 in run 3.

## 7. Modularity

- The Arrow filter does not depend on the model. Every token-id rejection filter in Halo goes through it, in bakes of
  every mode and in runtime tokenization. It helps the data-processing row, which ran 1.357x in run 2 with the other
  two changes.
- The C pickler does not depend on the model. It serves every multi-worker coordinated map or filter. Its gain grows
  with the Python state a captured object holds.
- The literal normalizer applies only to tokenizers whose normalizer is literal `Replace` steps, such as Gemma 4's.
  Other tokenizers are left alone.
- Other models' rows share the first two code paths. They were not measured on Modal.

## 8. Reused work and sources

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
- Our own work: the stage analysis, the fingerprint finding, the three changes with their dispatch and guards, the
  literal-normalizer equivalence rule and its probe guard, the tests, the local harness and the Modal job.
- Data and model, both fixed by the row: the FineWeb-Edu sample (`HuggingFaceFW/fineweb-edu`, revision `87f09149`,
  `sample/10BT/000_00000.parquet`, 100,000 rows) and the Gemma 4 tokenizer (`google/gemma-4-26B-A4B-it`, revision
  `4d7ae498`).

## 9. Platforms used

- Modal ran every kit measurement on CPU containers with 32 CPUs and 64 GiB, from the public image
  `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. The runs cost, from Modal's billing reports: attempt 1 $0.0014 (a
  crash loop), attempt 2 $1.19 (lost when the client slept), attempt 3 $2.56 (rerun after a preemption), night run 1
  $0.21 (cancelled when the Mac slept), run 2 $1.20 and run 3 $0.56. The total is $5.76, paid from credits. The job is
  [modal_bench.py](modal_bench.py). It is deployed and spawned, and it resumes from its status file.
- Claude Code (Claude Opus 5.5) was the coding agent. A second session reviewed the work.
- An Apple M2 ran the local analysis and the local A/B tests.

## 10. Limits and next steps

- The workers are still idle part of the time: 0.65 CPU-seconds per pinned CPU and second on the head (run 2, median).
- Next ideas: a batched map, with one tokenizer call and one Arrow batch per worker batch; smaller shards to shorten
  the map tail; and the serial loads and cache key inside the clock.
- The Arrow filter and the normalizer were not measured alone on Modal.
- Not measured: other models' rows, chat-mode bakes and gigatoken.
- Official numbers for the final commit: TO BE FILLED FROM THE FINAL RUN.
