# Plan: B (overlap the tokenizer and sample loads) and C (a cheaper map cache key)

No code yet. The Linux numbers come from Modal base-1 (night log, step 2: 35.6 s clock; tokenizer load 1.95 s,
sample load 1.31 s, Halo's map cache key 1.07 s) and the usage-map trace (`usage-map/NOTES.md`: ~4.5 s of loads and
cache key before any fork, with all 16 workers idle). The cache-key figure is from attempt 3's log, one launch, on
stock code (before idea 2's balanced map). Today's head clock: ~19.6 s on the tokenization row (run 6), ~21.7 s on the
data-processing row.

## B. Load the tokenizer and the sample at the same time

Where the two loads run, one after the other:

| row | caller (inside the clock) | can Halo overlap them? |
|---|---|---|
| tokenization | the kit's `measure_tokenization` (`scripts/benchmarks/reference/preparation.py`): `load_tokenizer(config)`, then `load_input_dataset(args)` | **no**: the order is kit code, which we do not edit; `load_tokenizer` gets no dataset path to start on, and returning a proxy or future in place of the tokenizer would break `type()` checks (`_encodes_through_backend`) and the kit's `tokenizer_sha256` |
| data processing | `run_dataset_preparation` (`halo/data/preprocessed/prepare_dataset_tool.py`): `load_tokenizer` / `load_vlm_processor`, then `load_input_dataset` | **yes**: both calls are Halo's |

Change (data-processing row only): in `run_dataset_preparation`, start `load_input_dataset(args)` on one worker thread,
load the tokenizer on the main thread, then join. An exception from either load is raised after the join, the
dataset's first (fail loud; no half-loaded state used). Log lines from the two loads interleave; nothing reads them.

How much can overlap: only work that releases the GIL. The sample load is `datasets`' Parquet builder converting the
file to an Arrow cache (pyarrow's read and Snappy decode, then the Arrow write, mostly outside the GIL). The tokenizer
load is the Rust parse of the 30 MB `tokenizer.json` (likely holds the GIL through PyO3) plus transformers building
its Python vocab and 514,906 merges (holds the GIL).

Expected saving: at most the shorter load, 1.31 s; realistically 0.4-1.0 s, depending on the GIL split, which we have
not measured. That is ~2-5% of the data-processing row. The tokenization row gets nothing.

Risks across the matrix: the bake is a collective on multi-rank runs, but both loads are per-rank reads before any
coordinated operation, so the threads touch no collective. A Hub or S3 source in the thread runs the same calls as
today. Peak RAM rises by the tokenizer's while the Arrow conversion runs (small).

First measurement (on Modal, one process, ~$0.05 inside the next run): the two loads alone, then both on threads, 5
times each, to read the real overlap before writing the change.

## C. A cheaper map cache key

What it costs: `_tokenizer_content_sig` (`halo/data/pipeline/map_cache_key.py`) hashes the tokenizer's content with
`backend.to_str()` (Rust writes ~30 MB of JSON), `json.loads` (Python parses it), pops `padding` and `truncation`,
`json.dumps(sort_keys=True)` and md5. That is 1.07 s per launch on stock (attempt 3). On the head the balanced map may
compute it twice: once for the plain map's name (`source` in `coordinated_map`), and again inside
`_cached_map_or_filter` for the range map, whose `functools.partial` carries the same tokenizer as `map_fn`. To
confirm first.

Options, cheapest change first:

1. **Compute it once per launch.** Memoize the content signature per tokenizer object for the process, keyed on the
   backend's identity together with a cheap guard of its state (`len(tokenizer)`, the added-tokens count, the
   special-token ids), so a tokenizer changed by `add_tokens` is hashed again. The key's value stays the same, so no
   cache is invalidated. It saves the second computation, if there is one: ~1 s.
2. **Hash without the Python JSON round trip.** Canonicalize with `orjson` (already in `uv.lock`, a transitive
   dependency, so it would only need a direct pin in `pyproject.toml`): `orjson.loads` then
   `orjson.dumps(option=OPT_SORT_KEYS)`, about 5-10x faster than the stdlib on 30 MB. The key's value changes once
   (different separators), so every cached map built before it is rebuilt one time, on every method. This needs a test
   that the signature is the same across processes and hash seeds for the roster's tokenizers. Expected: from ~1.0 s
   to ~0.2-0.3 s per computation.
3. Hash `to_str()` raw, with only the two mutable fields neutralized. Rejected: the JSON may carry Rust `HashMap`s
   (post-processor special tokens, added vocabulary) whose order can differ per process, which is exactly what the
   sort in today's code guards against.

Expected saving: with 1 and 2 together, ~0.8 s if the key is computed once per launch today, ~1.8 s if twice. That is
~4-9% of the tokenization row's ~19.6 s and ~4-8% of the data-processing row (same map). Option 1 alone saves 0 or
~1 s.

Risks: the key decides whether a cached map is reused. A wrong key is silent wrong data on resume, so both options
need tests that fail on a changed tokenizer (`add_tokens`, a changed chat template, a changed normalizer) and pass
across hash seeds. A key change also re-runs every user's cached maps once (option 2 only).

First measurement (on Modal, one process, ~$0.05): count the calls to `_tokenizer_content_sig` in one kit launch of
the tokenization row at the head, and time its four parts (to_str, loads, dumps, md5), stdlib against orjson.

## Order and decision

C before B: it covers both Gemma rows and has the larger expected saving. Both measurements fit in one step of the
next Modal run (~$0.10 together). Then code only for what the measurement supports, a local single-process check, and
Linux screening at 5 repeats, under the same rule: a change stays only if it is outside noise on Linux.
