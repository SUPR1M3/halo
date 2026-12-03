# Faster Gemma 4 tokenization in Halo's bake

Team lead: @SUPR1M3

Track opt-gemma, category tokenization, model `google/gemma-4-26B-A4B-it`, reference row
`gemma4-26b-a4b-tokenization-cpu16`, code on the branch `submission/opt-gemma`.

Every number comes from a `compare.py report` or from [NIGHT_LOG.md](NIGHT_LOG.md). Each one names its run, its
commits, its repeats and its spread. A number measured in a single launch says "one launch". "Modal" means the
reference kit on Linux. "Local" means [stage_mp.py](stage_mp.py), a copy of the row's tokenize stage, on an 8-core
Apple M2. Only Modal numbers decide: section 6 sets the Mac against Linux.

## 1. Summary

opt-gemma, tokenization. Four changes to Halo's tokenize stage, with bit-identical output.
Modal run 6 (base `db5cca3f`, head `c9189e62`, 5 repeats): **1.839x** on `gemma4-26b-a4b-tokenization-cpu16`, 1.785x on
its data-processing row, and 1.32x to 1.67x on the gpt-oss and Qwen3 rows.
- Arrow rejection filter; C pickler for map callables; workers inherit the callable through fork; the map split by text.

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

## 3. The four changes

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
is never pickled for the workers. All pass in the image (run 6), except that file's two multi-rank gloo tests, which
stop on Modal's port range in every run.

Gain. Modal run 6, the official head without this change (`9b7f9809`) against the head: 4,540,027 to 5,379,382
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

Gain. Modal run 6, the official head without it (`e5e12681`) against the head: 4,674,296 to 5,395,991 tokens/s,
**1.154x**, outside noise (spreads 9.5% and 6.4%, margin 10.3%). Local: +4.3% (spreads 0.6% and 0.1%). Lines: halo
+58 -2, tests +121, docs +6.

### 3.5 Together (Modal run 6)

Base `db5cca3f`, official head `c9189e62`, whose Halo code `submission/opt-gemma` holds unchanged, 5 interleaved repeats per side after one
discarded warm-up, 16 workers pinned to CPUs 0-15; inputs, batch digests, cold launches and whole launch passed on
every repeat.

| row | base median (spread) | head median (spread) | speedup |
|---|---|---|---|
| gemma4-26b-a4b-tokenization-cpu16 (text-tokens/s) | 2,871,500 (3.2%) | 5,281,284 (2.1%) | 1.839 |
| gemma4-26b-a4b-data-processing-cpu16 (rows/s) | 2,570.3 (5.2%) | 4,587.6 (6.1%) | 1.785 |

In all, the four changes add 252 and remove 30 lines in 4 files under `halo/`, add 515 and remove 8 lines of tests,
and add 18 and remove 1 line of docs.

## 4. The same changes on other models (Modal run 6)

Every `*-tokenization-cpu16` and `*-data-processing-cpu16` row runs the same config and sample; only the tokenizer
differs, as the [modularity notes](../modularity/NOTES.md) show. Same base and head as 3.5:

| row | base median (spread) | head median (spread) | speedup |
|---|---|---|---|
| gpt-oss-20b-tokenization-cpu16 (text-tokens/s) | 3,368,074 (4.5%) | 4,451,824 (4.0%) | 1.322 |
| qwen3-4b-tokenization-cpu16 (text-tokens/s) | 3,233,073 (7.3%) | 5,386,122 (1.6%) | 1.666 |
| qwen3-4b-data-processing-cpu16 (rows/s) | 2,737.6 (7.7%) | 4,530.0 (6.3%) | 1.655 |

All outside noise. gpt-oss's tokenizer holds no Python tables, so the pickle changes do little there; Qwen3's holds
151,387 merges in Python, so it gains from 3.2 and 3.3 like Gemma.

## 5. Not in the official head

- The exact word split kept the ids but made Modal attempt 3 slower (0.903, outside noise); reverted (`856e2be6`).
- The literal normalizer as `str.replace` kept the ids; on Modal run 4 it moved the head by +0.4% inside a 7.0% margin;
  reverted (`5ad7025a`).
- Dropping rejected rows inside the map (`ed56be5a`), measured on Modal run 8: base `c9189e62` (official head) 5,191,373
  text-tokens/s median, spread 8.2%; head `8cf0431d` (with it) 5,481,664, spread 5.0%. The medians differ by +5.6% and
  the head saves 1.1 s per launch, but compare.py rates the point within noise (margin 7.3%), so it is not in the
  official head. Locally it was +0.4%, also within noise.

## 6. The Mac against Linux

| | Mac | Linux (Modal) |
|---|---|---|
| word split | +11.6% median, within noise | 0.903, slower, outside noise |
| C pickler | +5.3%, edge of noise | 1.228, outside noise |
| literal normalizer | +6.3%, outside noise | +0.4%, within noise |
| filter fused into the map | +0.4%, within noise | +5.6% medians, within noise (margin 7.3%) |
| synchronized CPU dips | every ~6 s in all workers | none |

On Linux dill pickled the Gemma 4 tokenizer in 6.87 s (one launch); on the Mac in 2.5 s. We measure on Linux only.

## 7. The map fingerprint

On the Mac only, two launches of the base gave different map fingerprints, with [fingerprint_check.py](fingerprint_check.py).
On Linux both sides are stable: run 6 ran [fingerprint_launches.py](fingerprint_launches.py), two launches with
`PYTHONHASHSEED` 1 and 2, and got `019e83e192a6ffd3` twice on the base and `bcd974d74e79d198` twice on the head. With
3.3 the fingerprint comes from the content-derived cache name.

## 8. Correctness

- Kit checks: inputs, batch digests, cold launches and whole launch passed on every repeat of every Modal run.
- Ruff: the repo's pinned 0.9.10 in the image, all checks passed (run 6).
- In-image tests on `c9189e62` (run 6): arrow_rejection_filter 15/15, map_callable_pickler 12/12, balanced_map 10/10,
  rejection_sentinels 13/13, preprocessing 30 passed and 10 skipped, test_conventions 16/16, import_layering 16/16;
  map_callable_pickling 17/19, its two multi-rank gloo tests stopped by Modal's port range
  (`ip_local_port_range starts at 16000`), as in every run, the base's own tests included.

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
- Our own work: the analysis and the Linux trace, the four changes with their guards, the tests, the local harnesses,
  the tracer and the Modal job.
- Data and models, fixed by the rows: the FineWeb-Edu sample (`HuggingFaceFW/fineweb-edu`, revision `87f09149`,
  `sample/10BT/000_00000.parquet`, 100,000 rows) and the tokenizers of `google/gemma-4-26B-A4B-it` (`4d7ae498`),
  `openai/gpt-oss-20b` (`6cee5e81`) and `Qwen/Qwen3-4B-Instruct-2507` (`cdbee75f`).

## 10. Platforms used

| Platform | What we used it for |
|---|---|
| Modal | Every reference-kit measurement and the Linux trace: CPU containers with 32 CPUs and 64 GiB from the public image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, the job in [modal_bench.py](modal_bench.py), deployed and spawned, resuming from its status file. Runs, from Modal's billing reports: attempt 1 $0.0014, attempt 2 $1.19, attempt 3 $2.56, night run 1 $0.21, run 2 $1.20, run 3 $0.58, run 4 $4.04, run 5 $0.61, run 6 $3.51, run 7 $0.12, run 8 $0.43; $14.45 in all, paid from credits. |
| Claude Code (Claude Opus 5.5) | The coding agent: analysis, the four changes, the tests, the harnesses, the Modal job and this writeup. A second session reviewed the work. |
| Apple M2 Mac | Local analysis, the local A/B tests with `stage_mp.py`, and the trace harness's first test. Its numbers guided the work; only Modal's decided. |

## 11. How to reproduce

From a checkout of the branch `submission/opt-gemma`, inside the public Halo image, on a host with 16 free CPUs:

```bash
python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-tokenization-cpu16 \
    --base db5cca3f2f529557a50dc9c76d116469dfbbdb32
python scripts/benchmarks/reference/compare.py report <root>/results/gemma4-26b-a4b-tokenization-cpu16
```

`run` measures the base commit and this checkout in turn, 5 interleaved repeats per side after one warm-up, and
`report` prints the table and the `result:` block in the manifest. One launch of either side alone:

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16
```

Run 6's `result.json` and report for both Gemma rows are in [results/run6](results/run6), as the manifest's
`artifacts` list them. The tests the changes
added: `tests/cpu/data/test_arrow_rejection_filter.py`, `test_map_callable_pickler.py`, `test_map_callable_pickling.py`
and `test_balanced_map.py`, run with `pytest` in the image.

## 12. Limits and next steps

- The map's start still costs each worker its wait for the task and the pool start. The loads before the map take
  about 3.4 s by the kit's `load_s`, and Halo's cache key 1.07 s in one launch, with every worker idle.
- Not measured on Modal: the other five models' rows, chat-mode bakes and gigatoken.
