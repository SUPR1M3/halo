# Usage map of the tokenize stage (analysis only; no Halo change)

Goal: see when and why the 16 workers are idle. On Modal the head's workers are busy about 0.65 of the time (0.65
CPU-seconds per pinned CPU and second, run 2, median of 5).

Library versions: the image's `uv.lock` and the local venv match exactly (datasets 5.0.1, multiprocess 0.70.19, dill
0.4.1, tokenizers 0.23.1, transformers 5.24.1, pyarrow 24.0.0), so the file and line references below hold in the
image. `site-packages/` means the venv's `lib/python3.12/site-packages/`.

## A. What the code does

1. Start method: fork, on Linux and on macOS. datasets imports `multiprocess as mp`
   (`datasets/arrow_dataset.py:56`) and opens `mp.Pool(num_proc)` for a map (`arrow_dataset.py:3620`), which uses
   multiprocess's default context. That default is fork on every POSIX platform: on darwin the line reads
   `_default_context = DefaultContext(_concrete_contexts['fork']) #FIXME: spawn` (`multiprocess/context.py:326`), and
   fork elsewhere (`:328`). Checked at runtime: `multiprocess.get_start_method()` is `fork` on the Mac, while the
   standard library's default there is `spawn`. The traces record the start method too (`summary.json`).
2. The kit's clocks (`scripts/benchmarks/reference/preparation.py`):
   - tokenization: `measure_tokenization` starts the CPU meter and the clock at lines 426-427, before
     `load_tokenizer` (428) and the sample load, and stops at line 434, right after `tokenize_dataset` returns (433);
     the digest is outside the clock.
   - data processing: `measure_data_processing` starts at lines 398-399, runs `run_dataset_preparation` (400), reads the
     artifact back (`read_artifact`, 401) and stops at line 402; so tokenize, filter, pack, save and the read-back are
     all inside.
3. The filter is a second pool pass, on base and head. `tokenize_dataset` calls `_drop_rejected_rows`, which calls
   `coordinated_filter` on the base (`halo/data/preprocessed/tokenization.py`, base `db5cca3f`) and
   `filter_rejected_rows` on the head (`halo/data/pipeline/coordinated_map.py`); both end in `Dataset.filter`, which
   runs `self.map(get_indices_from_mask_function, ...)` (`arrow_dataset.py:4253`), so a second `mp.Pool` and a second
   Manager. The head only makes each worker's batch cheaper.
4. Pickles per map. datasets hashes the callable once in the main process for the output fingerprint
   (`update_fingerprint`, `arrow_dataset.py:3444`); with `_PickledOnceCallable` that first `__reduce__` builds the
   payload. Each shard is then one pool task, `pool.apply_async(_write_generator_to_queue, (queue, func, kwargs))`
   (`datasets/utils/py_utils.py:605`), and the task's kwargs carry the callable: the pool's task thread pickles each
   task in turn, reusing the cached payload bytes but copying them into every task (16 tasks of ~26 MB for Gemma 4).
   Each worker gets one task (shards = `num_proc`) and unpickles the payload once. Results and progress flow back
   through a Manager queue (`py_utils.py:602-610`), a separate forked process that the main process polls every 50 ms.
5. Shards and writes. Shards are contiguous (`arrow_dataset.py:3560`, `contiguous=True`) with equal row counts, not equal
   text: `div = len // num_shards`, the first `len % num_shards` shards one row longer (`arrow_dataset.py:5309-5313`).
   A per-row map buffers its output rows and writes them every `writer_batch_size` rows, default 1000
   (`arrow_dataset.py:3681`), through `ArrowWriter.write_examples_on_file` (`datasets/arrow_writer.py:624`).

## B. The tracer

- [trace_stage.py](trace_stage.py): a copy of the row's stage ([stage_mp.py](../gemma-tokenization/stage_mp.py)) that
  writes phase events (pid, role, op, phase, start, end, with `time.monotonic_ns()`) to one file per process, and a
  main-process thread that samples every process's CPU % every 50 ms with psutil. Main phases: tokenizer load, sample
  load, fingerprint, payload pickle, manager start, pool start, waiting for the first result, result collection,
  concat. Worker phases: process start, unpickle, each 1000-row batch (encode, row build, the rest), its Arrow write,
  the shard. It patches datasets and multiprocess in its own process only; forked workers inherit the patches.
- [plot_map.py](plot_map.py): the swimlane timeline (SVG, then PNG with macOS `qlmanage`) and `gaps.json`.
- py-spy and VizTracer are not installed on the Mac; py-spy 0.4.2 is in the image (`uv.lock`), so the Linux run adds a
  py-spy speedscope trace of one real kit launch (`compare.py measure`), allowed to fail if the sandbox refuses ptrace.

## C. Local test (Mac only: the tracer works; no conclusions from it)

[local-mac-head-4w/](local-mac-head-4w/): head (Arrow filter and C pickler), Gemma 4, 4 workers, one launch, idle Mac
except a browser tab. 103,527,061 tokens, kit `content_sha256` dae5e4493a27859e (the row's). Stage 41.06 s.

![local timeline](local-mac-head-4w/timeline.png)

What it shows (one launch, Mac):
- Main: tokenizer load 0.99 s and sample load 1.41 s with every worker still unforked; payload pickle 0.35 s inside
  the fingerprint; pool start 0.02 s; 1.42 s until the first result.
- Workers: after the fork each waits 0.45-0.50 s for its task, then unpickles the tokenizer for 1.24-1.31 s. Then
  batches: encode 32.8-34.5 s, row build 0.05 s, Arrow writes 1.25-1.29 s (26 writes), the rest about 0.7 s.
- Map tail: the 4 shards end 0.0, 0.62, 1.02 and 1.82 s before the map does (equal rows, unequal text).
- Filter (Arrow, head): the whole second pass takes 0.27 s, pool and Manager included.
- The CPU lines dip at the same moments in all workers about every 6 s; the cause is not known yet.

## D. Gaps and ideas (to fill from the Linux run; Mac numbers only as a guide)

| gap | Mac, head, 4 workers (one launch) | cause | candidate change | expected gain | risk to ids / digests / rejected counts | lines |
|---|---|---|---|---|---|---|
| 1. start | ~1.8 s per worker before its first row, plus 2.4 s of serial loads before the map | task send copies the payload into every task; each worker unpickles it; loads are serial | idea (b) | up to ~1.8 s of the map's start on Mac; Linux unknown (16 serial task sends) | none if the inherited object is the same; must fall back to pickling where the start method is not fork | ~40 |
| 2. map tail | 0.6-1.8 s | contiguous shards of equal rows, unequal text | shard boundaries by text length (datasets has no option; needs Halo to shard itself) | ~1 s | row order must stay; risk if shards change order | ~60, intrusive |
| 3. map to filter | concat ~0 s, second pool and Manager ~0.1 s, filter 0.27 s in all | a second `Dataset.filter` pass | idea (a) | ~0.3 s | rejected-row count and the all-dropped refusal must be computed in the map | ~30 |
| 4. Arrow writes | 1.25-1.29 s per worker (3.6% of a shard) | the per-row map buffers Python lists and converts every 1000 rows | a batched map returning Arrow arrays | part of 1.3 s per worker | none if the arrays hold the same values | ~40 |

Idea (a), the filter fused into the map: a batched map may return fewer rows than it gets, so the rejection could be
dropped inside the tokenizing map and the second pool pass removed. On the head the filter pass is already only
0.27 s (Mac), so the gain is small; the map must also count the rows it drops for `report_rejected_rows` and keep the
refusal when every row is dropped.

Idea (b), workers inherit the tokenizer: under fork, the workers are children of the main process after the payload
exists, so they already hold the tokenizer in memory. The callable could travel as a key into a module-level table
set before the pool starts, and a worker would look it up instead of unpickling 26 MB. Checks: the `datasets`
fingerprint is taken from the pickle of the callable, so the key must be content-derived (Halo's own cache key is)
for the fingerprint to stay deterministic; where the start method is not fork, it must fall back to the payload.
tokenizers disables its own Rust parallelism in a child forked after the parent used it, and prints a warning; the
per-row `encode` uses no thread pool, so ids are unaffected, but the warning and the variable it sets must be checked.

## E. The Linux run (Modal run 5: one launch per side)

Modal, 32-CPU container, the public Halo image, `trace_stage.py` with 16 workers under `taskset -c 0-15`, fork
(`summary.json`). Both sides wrote 103,527,061 tokens with the kit's `content_sha256` dae5e4493a27859e. Stock
(base code path) stage 45.70 s; head (Arrow filter + C pickler) 33.01 s.

![Linux, stock](linux-16w-stock/timeline.png)

![Linux, head](linux-16w-arrow_cpickle/timeline.png)

Caveat on the loads: the tracer's "tokenizer load" took 10.74 s (stock) and 7.58 s (head), against the kit's 3.38 s
for both loads together (`load_s`, run 2 head-1). The tracer pays cold imports inside that phase (its first
`AutoTokenizer` call pulls in transformers' tokenizer modules), which Halo does before the kit's clock starts. So the
loads below come from the kit, and the busy fractions are given from the end of the loads.

### Busy fraction against the kit

| | stage (tracer) | CPU-s per pinned CPU-s, whole tracer clock | same, from the end of the loads | kit, run 2 head-1 |
|---|---|---|---|---|
| stock | 45.70 s | 0.415 | 0.556 | 0.60 (base median, run 2) |
| head | 33.01 s | 0.485 | 0.663 | 0.656 (292.78 CPU-s / (16 x 27.888 s)) |

From the end of the loads the head trace matches the kit (0.663 against 0.656): the map is representative. Inside
the map, the median worker is busy 0.62 of the map on stock and 0.80 on the head.

### Where the idle time is (head, Linux)

| part | seconds (head) | stock | who is idle | source |
|---|---|---|---|---|
| loads before the map | ~3.4 (kit `load_s`) + 1.07 Halo cache key (attempt 3 log, one launch) | same | all 16 workers (not yet forked) | kit recording, launch log |
| map start: payload pickle in the fingerprint | 0.61 | **6.87** (dill) | all 16 | main `payload pickle` |
| map start: pool start + Manager | 0.52 + 0.09 | 0.54 + 0.09 | all 16 | main |
| map start: 16 task sends, one after another | 1.13 send + 0.11 pickle (25.5 MB each, 0.05-0.09 s per send) | 1.16 + 0.11 | each worker until its task arrives | main `task send` |
| map start: per-worker wait for its task | 1.35-2.51 (mean 1.88) | 7.65-8.83 (mean 8.19) | that worker | worker gaps |
| map start: per-worker task load (unpickle) | 2.18-2.50 | 2.09-2.35 | that worker (busy unpickling) | worker `task load` |
| map: encode | 12.65-16.47 per worker | 12.28-15.67 | (busy) | batches |
| map: Arrow writes | 0.84-1.06 per worker | 0.83-1.05 | (busy) | `arrow write` |
| map inside gaps | 0 | 0 | | worker gaps |
| map tail | 0.38-3.85 (mean 2.57) | 0.39-3.72 (mean 2.35) | finished workers | worker gaps |
| filter pass | 1.05 (pool 0.41, Manager 0.06, shards 0.17-0.19) | 5.24 (shards 3.7-4.0) | all but the filter | main, filter workers |

Answers:
1. The idle time sits at the map's start and tail and outside the map. Inside a shard no worker idles 0.2 s or more.
   On the head, per worker: ~4.5 s of loads and cache key before any fork, ~1.9 s waiting for its task, ~2.3 s
   unpickling, ~2.6 s of tail, ~1 s of filter pass.
2. Payload transfer on Linux: the 16 tasks of 25.5 MB each go out one after another in 1.13-1.16 s (0.05 s for the
   first, 0.09-0.10 s for the last); each worker then spends 2.09-2.50 s loading its task, which is the tokenizer's
   unpickle. On stock, building the payload itself (dill, inside the fingerprint) took 6.87 s; the C pickler takes
   0.61 s.
3. The CPU dips: none on Linux. The analysis counts a dip when at least 3/4 of the running workers sit under 50% CPU in
   the same 50 ms sample; it found none in either trace, and the lanes' CPU lines are flat. Worker GC: 545-557
   collections of 1 ms or more, 2.5-2.7 s in all across 16 workers, the longest 80 ms, not aligned across workers. The
   Mac's synchronized dips are a Mac effect.

### Ideas ranked by expected Linux seconds saved (head, one launch, ~33 s tracer clock / ~31 s kit clock)

| rank | idea | what it removes (Linux numbers above) | expected saving | risk to ids, batch digests, rejected counts | lines (estimate) |
|---|---|---|---|---|---|
| 1 | (b) workers inherit the tokenizer under fork | the 16 serial task sends (1.13 s), each worker's 2.1-2.5 s unpickle, the 0.61 s payload pickle | ~3-4 s: the last worker starts ~3.5 s earlier | none if the inherited objects are the same; needs a fallback where the start method is not fork, and a content-derived key for the datasets fingerprint | ~40 |
| 2 | balance the map tail (new) | 0.4-3.9 s of tail (the slowest shard 18.3 s, the fastest 14.2 s, equal rows of unequal text) | ~1.5-2.5 s | row order must stay; needs shard boundaries by text length, which datasets does not offer | ~60, intrusive |
| 3 | overlap or trim the serial work before the map (new) | ~3.4 s of loads and the 1.07 s cache key, with no worker running | ~1-2 s (the sample load is Arrow I/O and can run beside the tokenizer load; the cache key's JSON round trip) | none for ids; the cache key's value must stay the same | ~20-40 |
| 4 | (a) fuse the filter into the map | the second pass: 0.41 s pool start, 0.06 s Manager, ~0.2 s of shards, result collection | ~0.8-1.0 s | the rejected-row count and the refusal when every row is dropped must move into the map | ~30 |
| 5 | Arrow output from a batched map (new) | part of the 0.84-1.06 s of Arrow writes per worker, in parallel | ~0.3-0.6 s | none if the arrays hold the same values | ~40 |

py-spy (allowed to fail): it ran over one real kit launch of the row but fell ~20 s behind sampling 17+ processes at
50 Hz and wrote no file ([linux-pyspy.txt](linux-pyspy.txt)). A retry would sample at 10 Hz.
