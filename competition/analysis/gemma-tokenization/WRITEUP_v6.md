# Faster Gemma 4 tokenization in Halo's bake

Team lead: @SUPR1M3

Track opt-gemma, category data-processing, model `google/gemma-4-26B-A4B-it`, main reference row
`gemma4-26b-a4b-data-processing-cpu16` (the organizers asked for the data-processing row as the main one), code on
the branch `submission/opt-gemma`.

Every number comes from a `compare.py report` or from [NIGHT_LOG.md](NIGHT_LOG.md). Each one names its run, its
commits, its repeats and its spread. A number measured in a single launch says "one launch". "Modal" means the
reference kit on Linux. "Local" means [stage_mp.py](stage_mp.py), a copy of the row's tokenize stage, on an 8-core
Apple M2. Only Modal numbers decide: section 6 sets the Mac against Linux.

## 1. Summary

opt-gemma, data-processing. Eight changes to Halo's tokenize stage, with bit-identical output.
Final run (base `db5cca3f`, head `f8ea0f23`, 5 repeats): **2.309x** on `gemma4-26b-a4b-data-processing-cpu16`, 2.565x
on its tokenization row, and 1.834x to 2.138x on the gpt-oss and Qwen3 rows. Every row is outside noise, and every
kit check passed on every repeat.
- Arrow rejection filter; C pickler for map callables; workers inherit the callable through fork; the map split by
  text; each batch encoded in one backend call; rejected rows left out inside that batched map, with no filter pass;
  the batched map returns an Arrow table; Gemma 4's literal normalizer runs as `str.replace`.

## 2. Where the time went (Linux)

The row times Halo's tokenize stage: load the tokenizer and the 100,000-row FineWeb-Edu sample, then
`tokenize_dataset` (`halo/data/preprocessed/tokenization.py`) runs a `datasets` map over 16 pinned workers, then a
filter drops rejected rows. On the base the workers are busy 0.60 CPU-seconds per pinned CPU and second (run 2, base
median of 5).

Modal run 5 traced the stage on Linux, one launch per side, 16 workers pinned to CPUs 0-15, with
[trace_stage.py](../usage-map/trace_stage.py); the [usage-map notes](../usage-map/NOTES.md) hold the data. Each process logged its
phases with `time.monotonic_ns()`, and a sampler read every process's CPU % every 50 ms. From the end of the loads,
the traced head used 0.663 CPU-seconds per pinned CPU and second; the kit measured 0.656 for the same head in run 2,
head-1, so the map in the trace is representative.

![Linux, stock](../usage-map/linux-16w-stock/timeline.png)

What the trace showed, one launch each, stock and head (the head then held the Arrow filter and the C pickler):

| part | stock (s) | head (s) | cause |
|---|---|---|---|
| payload pickle before the pool | 6.87 | 0.61 | dill walks the tokenizer's 514,906 merges in pure Python |
| 16 task sends, one after another | 1.16 | 1.13 | each task carries a 25.5 MB pickle |
| each worker waiting for its task | 7.65-8.83 | 1.35-2.51 | the pickle and the sends above |
| each worker unpickling its task | 2.09-2.35 | 2.18-2.50 | the tokenizer is rebuilt in every worker |
| map tail | 0.39-3.72 | 0.38-3.85 | contiguous shards of equal rows, unequal text |
| idle inside a shard | 0 | 0 | |
| filter pass | 5.24 | 1.05 | Python lists, then a second pool |

No CPU dips across workers on Linux; the Mac's synchronized dips were a Mac effect. Worker garbage collection came
to 2.5-2.7 s across all 16 workers, the longest pause 80 ms.

## 3. The eight changes

Lines are the added and removed lines of each commit (`git show --numstat`).

### 3.1 Arrow rejection filter, commit `ec929399`

`filter_rejected_rows` in [coordinated_map.py](../../../halo/data/pipeline/coordinated_map.py) runs the coordinated
filter with `batched=True` on an Arrow-formatted dataset and decides with `valid_token_rows` in
[rejected_rows.py](../../../halo/data/pipeline/rejected_rows.py), built on pyarrow's list kernels. It keeps exactly the
rows `is_valid_example` keeps; other column types keep the Python predicate. Tests:
[test_arrow_rejection_filter.py](../../../tests/cpu/data/test_arrow_rejection_filter.py), 15/15 in the image (run 6).

Gain: Modal run 4, head without this commit (`a19a598e`) against the head: medians 3,117,661 and 3,626,168 tokens/s
(+16.3%, spreads 15.0% and 15.2%, ranges do not overlap), rated within noise by compare.py (margin 17.2%). Local:
+22.7% (8 workers, 5 pairs, spreads 2.3% and 2.5%). Lines: halo +69 -13, tests +126, docs +5.

### 3.2 C pickler for map callables, commit `03c9c0dc`

`pickle_map_callable` in [map_callable_pickler.py](../../../halo/data/pipeline/map_callable_pickler.py) keeps dill for
the callable and hands each captured object to the C pickler through `reducer_override` when it takes the object
whole. It is the pickle that travels wherever the pool does not start by fork (3.3). Tests:
[test_map_callable_pickler.py](../../../tests/cpu/data/test_map_callable_pickler.py), 12/12 in the image (run 6).

Gain: Modal run 3, head without it (`0043924a`) against head `2131ee75`: 3,146,225 to 3,863,755 tokens/s, **1.228x**,
outside noise (spreads 12.7% and 10.5%). Local: +5.3%. Lines: halo +49 -2, tests +137, docs +5 -1.

### 3.3 Workers inherit the callable through fork, commit `dc2fc4ed`

What it does. datasets' map pool starts by fork on Linux and macOS, so its workers are copies of the main process.
While a map runs, `held_for_forked_workers` holds its callable in a module table under the map's content-derived
cache name; each task carries only that key, and a worker looks the callable up in the table it inherited. `datasets`
fingerprints the map from the same key. A pool started any other way gets the pickle of 3.2. The entry leaves the
table when the operation ends, also on an error.

Why ids cannot change. The worker runs the very object the main process built, not a copy rebuilt from bytes. The
cache name and the fingerprint follow the tokenizer's content, so a tokenizer with other content never reuses a
cached result.

Tests. In [test_map_callable_pickler.py](../../../tests/cpu/data/test_map_callable_pickler.py): the table holds the
callable only inside its block (fails if the cleanup is removed); spawn and forkserver get no key; a different
tokenizer never shares the fingerprint or cache name, and equal content does; ids are unchanged after the parent used
tokenizers' Rust thread pool before the fork; a real spawn-started map in a subprocess. In
[test_map_callable_pickling.py](../../../tests/cpu/data/test_map_callable_pickling.py): under fork the captured state
is never pickled for the workers. All pass in the image (run 9, with the port range widened; in run 6 that file's
two multi-rank gloo tests stopped on Modal's port range).

Gain. Modal run 6, run 6's head (`c9189e62`) without this change (`9b7f9809`) against `c9189e62`: 4,540,027 to 5,379,382
tokens/s, **1.185x**, outside noise (spreads 3.4% and 3.9%, margin 4.6%). Local: +9.4% (4 workers, 5 pairs, spreads
1.9% and 0.6%); no tokenizers fork warning. Lines: halo +81 -18, tests +135 -12, docs +7 -5.

### 3.4 The map split by text, not rows, commit `a79fdf84`

What it does. `datasets` hands each worker a contiguous shard with an equal number of rows. With `balance_by`,
`coordinated_map` instead maps a table of contiguous row ranges with equal numbers of characters, 64 per worker,
through the same per-row function; `datasets` gives each worker an equal count of ranges, so equal text, and each call
returns a few hundred rows. It applies to a per-row map that drops every source column; `tokenize_dataset` uses it
for text rows.

Why ids cannot change. Every row goes through the same function, in the same order. The ranges' map is keyed on the
plain map's cache name.

Tests. [test_balanced_map.py](../../../tests/cpu/data/test_balanced_map.py): the ranges are contiguous, in order and
split the text evenly; the balanced map writes the plain map's rows, order, values and features, on a table and on an
index-mapped dataset, at 2 and 4 workers; the cache name follows the row function; other map arguments are refused.
10/10 in the image (run 6).

Gain. Modal run 6, run 6's head (`c9189e62`) without it (`e5e12681`) against `c9189e62`: 4,674,296 to 5,395,991 tokens/s,
**1.154x**, outside noise (spreads 9.5% and 6.4%, margin 10.3%). Local: +4.3% (spreads 0.6% and 0.1%). Lines: halo
+58 -2, tests +121, docs +6.

### 3.5 Each batch encoded in one backend call, commits `deddf815` and `ea2bc812`

What it does. The text map used to call `tokenizer(text)` once per row: each call goes through transformers' Python
wrapper (argument checks, a `BatchEncoding`, offsets the bake never reads). `tokenize_dataset` now runs the map
batched, and `encode_text_ids` in [text_rows.py](../../../halo/data/pipeline/text_rows.py) hands the whole batch to
the Rust backend in one call to `encode_batch_fast`, the `tokenizers` library's batch encode that skips offsets. Each
balanced range of 3.4 is one batch. A tokenizer whose `__call__` or `_encode_plus` is its own, or a slow tokenizer,
is still called per text.

Why ids cannot change. Before the call, the backend is set the way transformers' own call sets it for
`add_special_tokens=False, truncation=False`: no truncation, no padding, and `encode_special_tokens` from the
tokenizer's `split_special_tokens`, so a setting an earlier call left on the backend cannot leak in. The EOS slot,
truncation and rejection rules are the per-row map's. Locally, on 10,000 rows, the batched ids equal the per-row ids
for the Gemma 4, Qwen3 and gpt-oss tokenizers at max_length 4096, with and without truncation, and at 64; the kit's batch digests
match on every Modal repeat.

Threads. The image and Halo both set `TOKENIZERS_PARALLELISM=false`, so `encode_batch_fast` runs
on one thread per worker. Modal run 9 checked inside forked map workers: one thread with CPU time, CPU over wall
0.99-1.00; the same call with the variable set to `true` used 49 threads. The gain is the Python per-row work saved,
not extra threads on the 16 pinned CPUs.

Tests. [test_batched_text_encode.py](../../../tests/cpu/data/test_batched_text_encode.py): a plain fast tokenizer
never takes the per-text call; truncation left on the backend does not cut the ids; `split_special_tokens` follows the
tokenizer, not an earlier call; a tokenizer with its own `__call__` is called per text; the row rules hold.
[test_balanced_map.py](../../../tests/cpu/data/test_balanced_map.py) runs the balanced map batched and per row.
Mutation checks: each guard removed made a test fail.

Gain. Modal run 9, a 5-repeat screening, `c9189e62` against `ea2bc812`: 5,335,138 to 5,961,129 text-tokens/s,
**1.117x**, outside noise (spreads 2.3% and 2.3%, margin 1.75%); the head saves 2.0 s of clock per launch. Lines:
halo +77 -34, tests +136 -17, docs +5 -2.

### 3.6 Rejected rows left out inside the batched map, commit `5637c0dc`

What it does. A batched map may return fewer rows than it gets, so the batch function of 3.5 leaves out the rows the
rejection filter would drop: no text, a blank text, or no ids after truncation. `tokenize_dataset` then runs no filter
pass. The filter pass was a second coordinated operation: its own pool start, its own cache name and a read of every
row's ids. The rejected count is the difference in rows, so the report and the refusal of a
split that loses every row are unchanged.

Why it is in the head now. Idea 3 (`ed56be5a`) did the same on the per-row map and was within noise on Modal run 8
(+5.6% medians, 1.1 s saved per launch, margin 7.3%), so it stayed out. On top of 3.5 it is outside noise (run 9:
+7.3%, 1.2 s saved, margin 2.96%). The saving per launch is about the same, 1.1 s and 1.2 s. Two things changed. Run
8's margin was set by one slow base repeat, a base spread of 8.2%; run 9's base spread was 1.5%. And 3.5 made the clock
shorter, so the same second is a larger share of it.

Tests. [test_batched_text_encode.py](../../../tests/cpu/data/test_batched_text_encode.py): the batch function leaves
the rejected rows out; `tokenize_dataset` keeps exactly the rows the filter kept and reports the same count at 1, 2
and 4 workers; a split that loses every row is refused with the same message.

Gain. Modal run 9, a 5-repeat screening, `ea2bc812` against `5637c0dc`: 6,020,811 to 6,458,478 text-tokens/s,
**1.073x**, outside noise (spreads 1.5% and 3.8%, margin 2.96%). Lines: halo +39 -34, tests +61 -17, docs +4 -2.

### 3.7 The batched map returns an Arrow table, commit `6b5b5087`

What it does. The batch function of 3.5 returned Python lists, and `datasets` converted every id, a Python int, back
into Arrow when it wrote the shard. It now returns a `pa.Table`: `input_ids` as `list<int32>` and `attention_mask` as
`list<int8>` ones on the same offsets. `_map_ranges` concatenates the ranges' tables, and `datasets.map` writes a table
as it is, on the balanced path and the plain one. A batch that keeps no row returns an empty table of the same schema.

Why ids cannot change. The ids are the encode's, written with the schema the list path wrote; on the Mac the written
shard was byte-identical (32,787,448 B, same sha256) for one worker's share of the Gemma 4 row.

Callers. `tokenize_dataset`'s text mode is the only production caller of `build_text_batch_processor`; chat-mode
bakes and the runtime tokenizers use another processor and are unchanged. Every caller in `halo/`, `scripts/` and
`tests/` was checked ([NIGHT_LOG.md](NIGHT_LOG.md), 2026-12-07); one test still read the result as a dict and was
fixed in `f8ea0f23`.

Tests. [test_text_map_arrow_output.py](../../../tests/cpu/data/test_text_map_arrow_output.py): the table writes the
list output's file, balanced and plain, truncated or not, with and without EOS, for the Gemma 4, Qwen3 and gpt-oss
release tokenizers; an empty batch is an empty table of the schema; a dict-returning batched function still extends
lists.

Gain. Modal run 10, a 5-repeat screening, `26185306` against `6b5b5087`: 6,286,311 to 6,638,348 text-tokens/s, +5.6%
at the median (spreads 5.8% and 4.6%), **inside the kit's noise margin of 5.97%**, so the kit counts it as 1.000. It
was kept under the screening rule of the time: every head repeat beat the base median and used fewer CPU seconds than
it (157-163 against 169.8). Lines: halo +18 -9, tests +152 -2, docs +4 -1.

### 3.8 Gemma 4's literal normalizer as `str.replace`, commit `8ce8cb21`

What it does. Gemma 4's backend normalizer is one `Replace` of a literal string (a space by `▁`). The Rust normalizer
keeps an alignment per byte, which the ids never read. `resolve_literal_normalizer` in
[text_rows.py](../../../halo/data/pipeline/text_rows.py) recognizes a normalizer that is exactly one literal `Replace`
and whose strings no added token holds or bounds on; `encode_text_ids` then applies it with `str.replace` and turns
the backend's normalizer off for that one call, restoring it after, also on an error. Any other tokenizer is encoded
as before.

Why ids cannot change. `str.replace` of a literal gives the text the Rust `Replace` gives, and the backend matches
added tokens on the raw text, which the guard keeps free of both strings. Tests compare against the stock encode on
hard text: runs of spaces, tabs, newlines and CRLF, the replacement character itself, code and HTML, CJK and Arabic
text, emoji sequences, combining and zero-width characters, and the EOS token inside a text, as one batch and one
text at a time.

Tests. [test_text_encode_paths.py](../../../tests/cpu/data/test_text_encode_paths.py): the guard refuses a
normalizer of another kind and an added token holding either string; the normalizer is restored after the call and
after an error; Gemma 4's ids equal the stock encode on the hard texts; the Gemma 4, Qwen3 and gpt-oss release
tokenizers keep their ids and their state. A mutation that replaces only the first
occurrence fails the tests.

Gain. Modal run 11, a 5-repeat screening, `6b5b5087` against `8ce8cb21`: 6,708,917 to 7,249,825 text-tokens/s,
**1.081x**, outside noise (spreads 5.6% and 4.2%, margin 6.44%), with 13.5% fewer CPU seconds per launch. This idea
was tried once before, row by row through `tokenizer(text)`, and was within noise on Linux (section 5); on the
batched encode of 3.5 the normalizer is a larger share of the work. Lines: halo +45 -4, tests +140, docs +5 -1.

### 3.9 Together (final run)

Base `db5cca3f`, final head `f8ea0f23`, 5 interleaved repeats per side after one discarded warm-up, 16 workers
pinned to CPUs 0-15. Modal run `final-eplusi-2`.

| row | base median (spread) | head median (spread) | speedup |
|---|---|---|---|
| gemma4-26b-a4b-data-processing-cpu16 (rows/s), main row | 2,530.0 (11.7%) | 5,842.5 (6.8%) | 2.309 |
| gemma4-26b-a4b-tokenization-cpu16 (text-tokens/s) | 2,679,366 (9.8%) | 6,873,519 (6.3%) | 2.565 |

Both are outside noise (margins 16.2% and 16.0%). The median launch, from start to exit, went from 67.0 s to 44.3 s
on the data-processing row and from 65.9 s to 43.4 s on the tokenization row. This container was slower than the one
of the earlier final run of the six-change head `26185306` (3,754,420 text-tokens/s on the same base commit there):
containers differ from run to run, which is why each run measures both sides in the same job, and a gain is read
only within its run.

In all, the eight changes add 394 and remove 74 lines in 5 files under `halo/`, add 969 and remove 9 lines of tests
in 8 files, and add 30 and remove 1 line of docs (`git diff --numstat db5cca3f f8ea0f23`).

## 4. The same changes on other models (final run)

Every `*-tokenization-cpu16` and `*-data-processing-cpu16` row runs the same config and sample; only the tokenizer
differs, as the [modularity notes](../modularity/NOTES.md) show. Same base and head as 3.7:

| row | base median (spread) | head median (spread) | speedup |
|---|---|---|---|
| gpt-oss-20b-tokenization-cpu16 (text-tokens/s) | 3,464,314 (3.4%) | 6,351,887 (9.6%) | 1.834 |
| qwen3-4b-tokenization-cpu16 (text-tokens/s) | 3,112,114 (5.9%) | 6,653,697 (3.6%) | 2.138 |
| qwen3-4b-data-processing-cpu16 (rows/s) | 2,671.7 (4.0%) | 5,341.3 (8.6%) | 1.999 |

All three are outside noise (margins 5.39%, 6.00% and 6.95%), and every kit check passed on every repeat.

gpt-oss's tokenizer holds no Python tables, so the pickle changes (3.2, 3.3) do little there; Qwen3's holds 151,387
merges in Python, so it gains from them like Gemma. The batched encode (3.5), the absent filter pass (3.6) and the
Arrow output (3.7) apply to every fast tokenizer. The literal normalizer (3.8) applies only where the normalizer is
one literal `Replace`: Gemma 4's is; gpt-oss's and Qwen3's are not, so they encode as before.

## 5. Not in the final head

- The exact word split kept the ids but made Modal attempt 3 slower (0.903, outside noise); reverted (`856e2be6`).
- The literal normalizer, first version: row by row through `tokenizer(text)`, it moved the head by +0.4% inside a
  7.0% margin on Modal run 4 and was reverted (`5ad7025a`). Rebuilt on the batched encode, it is 3.8.
- The exact word split again, on the batched encode, and a larger BPE word cache: both kept the ids and were inside
  noise on Modal run 11 (+1.1% and +2.5%), with fewer CPU seconds. The organizers score optimizations by the
  end-to-end gain of one full run, data preparation plus a training pass, in which data preparation is about 0.2% to
  0.5%; for that, the two were not worth about 80 lines in `halo/` and a private `tokenizers` API. They stay on the
  branch `opt/encode-ideas`.
- Loading the tokenizer and the sample at the same time: it could only apply to the data-processing row (the
  tokenization row's load order is the kit's code), for at most the 1.31 s sample load, likely within noise. Not built.
- A cheaper map cache key: on the head the tokenizer's content hash runs once per launch, 0.62 s on the Mac for
  Gemma 4. Hashing the backend's raw JSON without sorting is not deterministic across processes, and the stdlib's
  faster options save 0.04 s. orjson would save about 0.26 s on the Mac, but the rerun installs nothing, so it would
  need a dependency the judges' run does not have. Not built.

## 6. The Mac against Linux

| | Mac | Linux (Modal) |
|---|---|---|
| word split | +11.6% median, within noise | 0.903, slower, outside noise |
| C pickler | +5.3%, edge of noise | 1.228, outside noise |
| literal normalizer, row by row (old version) | +6.3%, outside noise | +0.4%, within noise |
| literal normalizer, batched (3.8) | not measured alone | 1.081, outside noise |
| filter fused into the per-row map (idea 3) | +0.4%, within noise | +5.6% medians, within noise (margin 7.3%) |
| synchronized CPU dips | every ~6 s in all workers | none |

On Linux dill pickled the Gemma 4 tokenizer in 6.87 s (one launch); on the Mac in 2.5 s. We measure on Linux only.

## 7. The map fingerprint

On the Mac only, two launches of the base gave different map fingerprints, with [fingerprint_check.py](fingerprint_check.py).
On Linux both sides are stable: run 6 ran [fingerprint_launches.py](fingerprint_launches.py), two launches with
`PYTHONHASHSEED` 1 and 2, and got `019e83e192a6ffd3` twice on the base and `bcd974d74e79d198` twice on the head. With
3.3 the fingerprint comes from the content-derived cache name.

## 8. Correctness

- Kit checks: inputs, batch digests, cold launches and whole launch passed on every repeat of every Modal run.
- Ruff: the repo's pinned 0.9.10 in the image, all checks passed (runs 6 and 9).
- In-image tests, all of `tests/cpu/data` with 8 xdist workers, Modal run 9: `ea2bc812` 1,766 passed, 294 skipped,
  0 failed; `5637c0dc` 1,771 passed, 294 skipped, 0 failed. Before the tests the job widened the container's
  ephemeral port range with `sysctl` (16000-65535 to 32768-60999), so the multi-rank gloo tests, stopped by the port
  range in runs 3 to 6, ran and passed; no test was retried.
- Final head `f8ea0f23`, the final run's test gate: first the repo's Hub seed (`python -m tests.common.hub_seed`)
  with `HALO_TEST_REQUIRE_HUB_CACHE=1`, so a seedable tokenizer missing from the cache fails its test instead of
  skipping it; then ruff 0.9.10, passed; then the whole `tests/cpu/data` folder with `-m cpu` and 8 xdist workers,
  which holds the three `coordinated_map` gloo files: **2,223 tests, 0 failed, 0 errors, 38 skipped**, no retry. Of
  the skips, 32 are model cases the flash-varlen tests leave out by design (a model class with no flash support, or
  mixers that read the varlen set) and 6 are `google/gemma-3-4b-it`, a gated repo the seed leaves out.
- A first attempt at the final run on `02e52ec8` stopped at its gate, before any timing, on one test:
  `test_map_callable_pickler.py`'s launch subprocess still read the batch function's output as a dict, and 3.7 made it
  a table. The test was fixed in `f8ea0f23` (one line, `.as_py()`); `halo/` is unchanged from `8ce8cb21`.

## 9. Reused work and sources

- pyarrow's list kernels `list_value_length`, `list_flatten` and `list_parent_indices`
  ([pyarrow.compute](https://arrow.apache.org/docs/python/api/compute.html)).
- `Pickler.reducer_override`, a standard library hook since Python 3.8
  ([pickle docs](https://docs.python.org/3/library/pickle.html#pickle.Pickler.reducer_override)). The idea of using it
  to bring the C pickler into a pickler of functions comes from
  [cloudpickle](https://github.com/cloudpipe/cloudpickle/blob/master/cloudpickle/cloudpickle.py), which subclasses the C
  `pickle.Pickler` and uses `reducer_override` for functions and classes. We do the reverse. No cloudpickle code is used.
- The HF datasets guide: tabular formats, Arrow among them, "enable faster data processing in map() or filter()"
  ([Process](https://huggingface.co/docs/datasets/process)).
- multiprocess's default start method, fork on Linux and macOS in its context module, which 3.3 relies on.
- `Tokenizer.encode_batch_fast`, an API of Hugging Face's [tokenizers](https://github.com/huggingface/tokenizers)
  library: one Rust call encodes a list of texts and skips the offsets. 3.5 calls it; the library's code is unchanged.
- Our own work: the analysis and the Linux trace, the eight changes with their guards, the tests, the local harnesses,
  the tracer and the Modal job.
- Data and models, fixed by the rows: the FineWeb-Edu sample (`HuggingFaceFW/fineweb-edu`, revision `87f09149`,
  `sample/10BT/000_00000.parquet`, 100,000 rows) and the tokenizers of `google/gemma-4-26B-A4B-it` (`4d7ae498`),
  `openai/gpt-oss-20b` (`6cee5e81`) and `Qwen/Qwen3-4B-Instruct-2507` (`cdbee75f`).

## 10. Platforms used

| Platform | What we used it for |
|---|---|
| Modal | Every reference-kit measurement and the Linux trace: CPU containers with 32 CPUs and 64 GiB from the public image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, the job in [modal_bench.py](modal_bench.py), deployed and spawned, resuming from its status file. Runs, from Modal's billing reports: attempt 1 $0.0014, attempt 2 $1.19, attempt 3 $2.56, night run 1 $0.21, run 2 $1.20, run 3 $0.58, run 4 $4.04, run 5 $0.61, run 6 $3.51, run 7 $0.12, run 8 $0.43, run 9 $3.23, final run of the six-change head: attempt 1 $0.53 (stopped at the test gate, nothing timed), attempt 2 $2.00; run 10 $0.63, run 11 $1.41, final run of the eight-change head: attempt 1 $0.30 (stopped at the test gate, nothing timed), attempt 2 $4.43; $26.98 in all. |
| Claude Code (Claude Opus 5.5) | The coding agent: analysis, the eight changes, the tests, the harnesses, the Modal job and this writeup. A second session reviewed the work. |
| Apple M2 Mac | Local analysis, the local A/B tests with `stage_mp.py`, and the trace harness's first test. Its numbers guided the work; only Modal's decided. |

## 11. How to reproduce

From a checkout of the branch `submission/opt-gemma`, inside the public Halo image, on a host with 16 free CPUs:

```bash
python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-data-processing-cpu16 \
    --base db5cca3f2f529557a50dc9c76d116469dfbbdb32
python scripts/benchmarks/reference/compare.py report <root>/results/gemma4-26b-a4b-data-processing-cpu16
```

`run` measures the base commit and this checkout in turn, 5 interleaved repeats per side after one warm-up, and
`report` prints the table and the `result:` block in the manifest. One launch of either side alone:

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-data-processing-cpu16
```

The final run's `result.json` and report for each of the five rows: [results/final-eplusi-2/](results/final-eplusi-2/),
one folder per row with `result.json` and `report.txt`, copied unchanged from the kit's output, with the gate's
summary in `gate.txt`. The tests the changes added: `tests/cpu/data/test_arrow_rejection_filter.py`,
`test_map_callable_pickler.py`, `test_map_callable_pickling.py`, `test_balanced_map.py`, `test_batched_text_encode.py`,
`test_text_map_arrow_output.py` and `test_text_encode_paths.py`, run with `pytest` in the image.

## 12. Limits and next steps

- The map's start still costs each worker its wait for the task and the pool start. The loads before the map take
  about 3.4 s by the kit's `load_s`, and Halo's cache key 1.07 s in one launch (stock code), with every worker idle.
- Not measured on Modal: the other five models' rows, chat-mode bakes and gigatoken.
- In the organizers' end-to-end score, one full run of data preparation plus a training pass, data preparation is
  about 0.2% to 0.5% of the clock, so this work moves that score very little.
