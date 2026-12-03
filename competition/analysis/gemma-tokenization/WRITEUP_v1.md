<!-- Superseded by WRITEUP_v3.md. -->

# Faster Gemma 4 tokenization in Halo's bake: writeup, version 1 (draft, not submitted)

Team lead: @SUPR1M3

Every number below comes from a `compare.py report` or from [NIGHT_LOG.md](NIGHT_LOG.md), and names its run, commits,
repeats and spread. "Modal" numbers are the reference kit on Linux; "local" numbers are
[stage_mp.py](stage_mp.py), a copy of the row's tokenize stage, on an 8-core M2.

## 1. Summary

opt-gemma, tokenization. Modal run 2 (base `db5cca3f`, head `cc799a95`, 5 repeats): 1.409x on
`gemma4-26b-a4b-tokenization-cpu16`, 1.357x on the data-processing row, bit-identical output. Final: TO BE FILLED FROM THE FINAL RUN.
- Arrow rejection filter: drop rejected rows by reading Arrow batches, not one Python list per row.
- C pickler for map callables: the captured tokenizer through the C pickler, dill only for the rest.
- Literal normalizer as `str.replace`: Gemma's `" "` to `"▁"` normalizer in Python, the Rust one off.

## 2. How the stage works, and where the time went

The row times Halo's tokenize stage: load the tokenizer, load the 100,000-row FineWeb-Edu sample, then
`tokenize_dataset` (`halo/data/preprocessed/tokenization.py`): a `datasets` map over 16 pinned workers that calls the
tokenizer once per row, then a filter that drops rejected rows.

On the base commit the workers are busy only part of the clock: compare.py reports 0.60 CPU-seconds per pinned CPU
and second (run 2, base median; attempt 3, base-1: 349 CPU-s / (16 x 35.6 s) = 0.61). The launch log of attempt 3's
base-1 (base `db5cca3f`) splits its 35.6 s clock:

| part | seconds | who works |
|---|---|---|
| tokenizer load | 1.95 | main process only |
| sample load | 1.31 | main process only |
| Halo's map cache key (parses and re-dumps the 30 MB tokenizer JSON) | 1.07 | main process only |
| map (tokenize) | 26.0 | 16 workers, after a serial start |
| filter (rejected rows) | 5.3 | 16 workers, pure Python |

A per-worker trace on the M2 (stage_mp.py with `STAGE_TRACE`, stock, 8 workers, one launch; map 31.8 s, filter 7.9 s)
shows three losses:
1. **Serial start.** Every worker starts 4.6 s after the map begins. The main process first pickles the row callable,
   with its captured tokenizer, through dill's pure-Python pickler (2.5 s: the tokenizer keeps its 514,906 merges and
   262,144-entry vocabulary as Python objects beside the Rust backend), `datasets` hashes that payload for the
   fingerprint, then the pool starts.
2. **Map tail.** Contiguous shards end unevenly: workers sit idle 0.3 to 2.6 s (mean 1.5 s) at the end of the map.
3. **Python filter.** `is_valid_example` runs once per row, so `datasets` turns each row's `input_ids` and
   `attention_mask` into Python lists, about 100 M tokens of list building, to read one length and one mask per row.

## 3. The three changes

LOC are added/removed lines from `git show --numstat` of each commit, split into `halo/`, tests and docs.

### 3.1 Arrow rejection filter (commit [ec929399](../../../halo/data/pipeline/rejected_rows.py))

**What.** `filter_rejected_rows` (`halo/data/pipeline/coordinated_map.py`) runs the same coordinated filter with
`batched=True` on an Arrow-formatted dataset and decides with `valid_token_rows` (`halo/data/pipeline/rejected_rows.py`),
which uses `pyarrow.compute` list kernels (`list_value_length`, `list_flatten`, `list_parent_indices`). Both callers
use it: `tokenize_dataset`'s filter and `coordinated_map_and_filter` (runtime tokenization of SFT, DPO and other runs).

**Why the ids cannot change.** The filter only selects rows; it writes no token. `valid_token_rows` encodes
`is_valid_example` for token rows: null or empty `input_ids` drop, a null mask keeps, a mask keeps the row only with a
non-zero value. Any other column type (GRPO's `prompt` strings or messages) or an already formatted dataset keeps the
Python predicate (`holds_token_id_rows`). The dataset comes back unformatted, with Halo's cache-key stamp.

**Tests.** [test_arrow_rejection_filter.py](../../../tests/cpu/data/test_arrow_rejection_filter.py): both predicates on
12 edge rows and 3,000 random rows, for 4 mask types and both list types; sliced and multi-chunk batches;
`filter_rejected_rows` against `coordinated_filter(is_valid_example)` at 1 and 2 workers; dataset dicts; text fields.
15/15 in the image (Modal run 2).

**Gain.** Local (stage_mp.py, 8 workers, 1 warm-up and 5 interleaved pairs): 2,530,240 to 3,105,903 tokens/s median
(**+22.7%**), spreads 2.3% and 2.5%, ranges disjoint; the filter fell from 8.20 s to 0.23 s. Not isolated on Modal:
attempt 3's timeline puts the Python filter at 5.3 s of the base's 35.6 s clock.

**LOC.** halo +69 -13, tests +126, docs +5.

### 3.2 C pickler for map callables (commit [03c9c0dc](../../../halo/data/pipeline/map_callable_pickler.py))

**What.** Halo already pickles a multi-worker map's callable once per map (`_PickledOnceCallable`). The new
`pickle_map_callable` keeps dill for the callable and hands each captured object to the C pickler through
`reducer_override`, when the C pickler takes it whole. Builtin values and containers, functions, classes and dill's own
helpers stay with dill, and so does any object whose C pickle names `__main__`, which a spawned worker may not hold.

**Why the ids cannot change.** Workers rebuild the same objects, only from a different byte stream: the tokenizer's
state round-trips through the C pickler exactly as through dill. Halo's cache key is taken from the bare callable
before it is wrapped, so it does not change.

**Tests.** [test_map_callable_pickler.py](../../../tests/cpu/data/test_map_callable_pickler.py): round trip; the C
pickler takes a plain capture; a capture reached twice stays one object; a capture the C pickler refuses (a lambda)
travels by dill; a function from `__main__` travels by dill (fails if the guard is removed); and the Gemma 4 tokenizer
pickles to the same bytes, and the map to the same `datasets` fingerprint, in two launches with different hash seeds.
6/6 in the image (Modal run 3), after a test-script fix (`2131ee75`; run 2 had 5/6, see section 6).

**Gain.** Modal run 3 (ablation, tokenization row, 5 repeats): base `0043924a` (the head with this commit reverted)
3,146,225 tokens/s median, spread 12.7%; head `2131ee75` 3,863,755, spread 10.5%: **1.228x, outside noise**, ranges
disjoint, 6.1 s saved per launch. Local (both sides with the Arrow filter, 8 workers, 5 pairs): 3,141,164 to
3,306,507 (+5.3%), spreads 3.1% and 5.9%, at the edge of noise; the main process used 2.2 s less CPU in every run.

**LOC.** halo +49 -2, tests +137 (+1 -1 in the fix), docs +5 -1.

### 3.3 Literal normalizer as `str.replace` (commit 7cb54d36 (`literal_normalizer.py`, removed in 5ad7025a))

**What.** Gemma 4's normalizer is only `Replace(" ", "▁")`. The Rust normalizer keeps an alignment for every
character it rewrites, which ids never read. For text rows under the `hf` backend, `literal_normalizer_in_python`
(`literal_normalizer.py`, removed in 5ad7025a) turns the backend's normalizer off for the map and yields a Python
replacement that the row processor (`build_text_row_processor`, `prepare_text`) applies before encoding; the
normalizer is restored when the map ends, also on an error.

**Why the ids cannot change.** It qualifies only for a literal-string `Replace` or a `Sequence` of them, where
`str.replace` does the same non-overlapping left-to-right replacement, and only while no added token holds a pattern
or a replacement: the backend splits added tokens off the raw text before normalizing (Gemma 4 has 24 added tokens,
none with a space or `▁`). Before the map it encodes 5 probe texts both ways and raises, with the normalizer restored,
on any difference. Chat rows and gigatoken keep the backend's normalizer.

**Tests.** test_literal_normalizer.py (removed in 5ad7025a): which normalizers
qualify (6 cases) and which added tokens disqualify; off inside the block, restored after it and after an error; the
probe refusal; a miniature Gemma pipeline under 2,000 fuzz strings; the real Gemma 4 tokenizer on adversarial text
(deep indentation, HTML, tabs, `▁` runs, 50,000-character lines, emoji, empty strings) and 12,000 random unicode
strings, 0 mismatches; the map workers' pickle; the bake's wiring and its gigatoken gate. 17/17 in the image (Modal
run 2). Local stage: identical ids on all 100,000 documents (sha 521eada2fffda9f8).

**Gain.** Local (both sides with the Arrow filter and the C pickler, 4 workers, 30 s cooldowns, 5 pairs): 2,793,317 to
2,969,794 tokens/s median (**+6.3%**), spread 0.7% on each side, ranges disjoint; worker CPU 137.2 to 127.6 s. Not
isolated on Modal.

**LOC.** halo +102 -12, tests +222, docs +8 -1.

### 3.4 Together, on Modal (run 2)

Base `db5cca3f`, head `cc799a95`, 5 interleaved repeats per side after one discarded warm-up per side, 16 workers
pinned to CPUs 0-15:

| row | base median | head median | speedup | base range (spread) | head range (spread) |
|---|---|---|---|---|---|
| tokenization (text-tokens/s) | 2,663,353 | 3,751,526 | 1.409 | 2,562,934 - 2,861,119 (11.2%) | 3,348,340 - 3,803,068 (12.1%) |
| data processing (rows/s) | 2,520.8 | 3,420.0 | 1.357 | 2,429 - 2,634 (8.1%) | 3,367 - 3,489 (3.6%) |

Both outside noise per compare.py; the head saves 11.3 s (tokenization) and 10.4 s (data processing) of clock per
launch. Total for the three changes: halo +220 -27 lines in 6 files, tests +485, docs +18 -2.

## 4. A failed idea: the exact word split

**Why it looked good.** Gemma 4's `tokenizer.json` normalizes `" "` to `"▁"` before a `Split(" ")` pre-tokenizer, so the
split never fires: each document reaches BPE as one word and the word cache never hits. A split
`(?<![>▁])▁+` (merged with the next piece), with cut points read off the vocabulary so no merge crosses one, kept the
ids: 0 of 100,000 documents differed (103,427,061 tokens without EOS). On one thread, per-row calls on 10,000
documents: 11.16 to 9.69 CPU-s (1.15x, 5 interleaved runs), and 12.81 to 10.49 CPU-s (1.22x, median of 3) in a second
measurement (README.txt).

**Why it lost on the real stage.** Modal attempt 3 (base `db5cca3f`, head `a2b214a0`, 5 repeats): run 1 0.931 (rated
within noise), run 2 **0.903 (-9.7%, outside noise)**: base 2,874,919 - 2,923,218 (1.7%), head 2,618,711 - 2,714,269
(3.6%); in one launch per side (head-1, base-1 of attempt 3) the map took 29.2 s against 26.0 s. Locally (4 workers, 6 ABBA runs per side) it won every pair, median
+11.6%, but with spreads of 39% and 19%, inside noise. It was reverted with a normal revert commit (`856e2be6`).

**Lesson.** The M2 and the Linux x86 host disagree on both sign and size: the split was faster on the Mac and slower on
Linux; the C pickler was +5.3% on the Mac and +22.8% on Linux. Only the kit on the target platform decides. The cause
of the split's loss on Linux is not known; more, smaller pre-tokens per document is a guess.

## 5. Extra finding: the map fingerprint was not stable on the base code

`datasets` fingerprints a map's output from the pickle of its callable. On the base code that pickle is dill's, and
dill's pickle of the Gemma 4 tokenizer is not deterministic: two launches on the same sample file, with the same input
fingerprint `ac9fd9beca352ea5`, gave map fingerprints `59695d774c9b4c2e` and `d519f235eeebb96e`
([fingerprint_check.py](fingerprint_check.py), local). The C pickle of the tokenizer gave the same bytes in 4 launches.
With the C pickler, the in-image test shows the same payload bytes and the same map fingerprint across two launches
with different `PYTHONHASHSEED` (Modal run 3). Halo's own cache keys did not depend on it, but any uncoordinated
`datasets` operation after the map now finds its cache across launches.

## 6. Correctness

- **Kit checks**: inputs, batch digests, cold launches and whole launch passed on every repeat of every Modal run
  (attempt 3, run 2 on both rows, run 3).
- **Fuzz and adversarial tests**: section 3; 0 mismatches.
- **Ruff**: the repo's pinned 0.9.10 in the image: all checks passed, 2,395 files formatted (runs 2 and 3).
- **In-image tests, run 2** (`cc799a95`): arrow_rejection_filter 15/15, literal_normalizer 17/17, rejection_sentinels
  13/13, preprocessing 30 passed and 10 skipped, test_conventions 16/16, import_layering 16/16 (896 subtests);
  map_callable_pickling 17/19: its 2 multi-rank gloo tests stop on Modal's port range
  (`ip_local_port_range starts at 16000`), as in attempt 3 on the base's own tests; map_callable_pickler 5/6: the
  cross-launch test's subprocess passed a datasets 5 `Column` to `json.dumps`, a bug in the test script, fixed in
  `2131ee75` and 6/6 in run 3.

## 7. Modularity

- **Arrow filter**: model-agnostic; every token-id rejection filter in Halo goes through it (bakes in every mode and
  runtime tokenization). It helps the data-processing row (run 2, 1.357x with the other two).
- **C pickler**: model-agnostic; every multi-worker coordinated map or filter. The gain grows with the Python state a
  captured object holds (Gemma 4's 514,906 merges).
- **Literal normalizer**: tokenizers whose normalizer is literal `Replace` only (Gemma 4 here); a model with another
  normalizer is left alone.
- Other models' rows (gpt-oss, Mistral, Qwen) share the first two code paths but were not measured.

## 8. Reused work and sources

- [pyarrow.compute](https://arrow.apache.org/docs/python/api/compute.html) list kernels for the filter.
- The C pickler with `reducer_override` ([Python docs](https://docs.python.org/3/library/pickle.html#pickle.Pickler.reducer_override))
  is the approach of [cloudpickle](https://github.com/cloudpipe/cloudpickle); no cloudpickle code is used (Ray's copy
  is in the image, unused).
- Batched filtering on Arrow-formatted data follows the [HF datasets processing guide](https://huggingface.co/docs/datasets/process).
- Original: the analysis (stage timeline, fingerprint instability), the dispatch and guards of each change, the
  literal-normalizer equivalence rule and its probe guard, the tests, the kit harness (stage_mp.py) and the Modal job.
- Data and model: the row's pinned FineWeb-Edu sample (`HuggingFaceFW/fineweb-edu`, revision `87f09149`,
  `sample/10BT/000_00000.parquet`, 100,000 rows) and the Gemma 4 tokenizer (`google/gemma-4-26B-A4B-it`, revision
  `4d7ae498`), both fixed by the row.

## 9. Platforms used

- **Modal**: CPU containers (32 CPUs, 64 GiB, image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`) for every kit run:
  attempt 1 ($0.0014, a crash loop), attempt 2 ($1.19, lost when the client slept), attempt 3 ($2.56, run twice after
  a preemption), night run 1 ($0.21, cancelled when the Mac slept), run 2 ($1.20), run 3 ($0.56). $5.76 metered in
  total, paid from credits. The job is [modal_bench.py](modal_bench.py): deployed and spawned, resumable from its
  status file.
- **Claude Code** (Claude Opus 5.5) as the coding agent, with a second session as reviewer.
- An Apple M2 for local analysis and A/Bs.

## 10. Limits and next steps

- The workers are still busy only part of the clock: 0.65 CPU-seconds per pinned CPU and second on the head (run 2).
- Next: a batched map (one tokenizer call and one Arrow batch per worker batch), smaller shards to cut the map tail,
  and the serial loads and cache key inside the clock.
- The Arrow filter and the normalizer were not isolated on Modal; their Modal shares are not measured.
- Not measured: other models' rows, chat-mode bakes, gigatoken.
- Official numbers for the final commit: TO BE FILLED FROM THE FINAL RUN.
