# ruff: noqa: T201
"""Idea E stage 1: one worker's share of the balanced text map (the first 64 of 16 * 64 ranges, contiguous), mapped in
one process as that worker maps it (ranges.map, batch_size=1, Halo's _map_ranges over build_text_batch_processor), with
today's list output or an Arrow output. Times the whole map (encode, conversion, write) and the encode alone.
Usage: arrow_out.py VARIANT TOKDIR PARQUET OUTDIR   VARIANT: today | arrow | arrow_np | gc_off | gc_freeze (the last two on today's code at HALO_TREE)
HF_DATASETS_CACHE must name a fresh directory. Prints one JSON line."""

import functools
import gc
import hashlib
import itertools
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import serial_profile as sp  # noqa: E402
from datasets import load_dataset  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

sys.meta_path.insert(0, sp.HaloFinder)
from halo.data.pipeline import coordinated_map as cm  # noqa: E402
from halo.data.pipeline import text_rows  # noqa: E402

VARIANT, TOKDIR, PARQUET, OUT = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4])
WORKERS = 16
encode_s = [0.0]
text_rows_encode = text_rows.encode_text_ids


def timed_encode(tokenizer, texts):
    t0 = time.perf_counter()
    out = text_rows_encode(tokenizer, texts)
    encode_s[0] += time.perf_counter() - t0
    return out


text_rows.encode_text_ids = timed_encode  # process_batch reads the module global at call time


def build_arrow_batch_processor(tokenizer, max_length, text_field="text", append_eos=True, truncate=True, how="pa"):
    """process_batch with Arrow output: input_ids list<int32>, attention_mask list<int8> on the same offsets."""
    eos_id = tokenizer.eos_token_id
    add_eos = append_eos and eos_id is not None
    cap = (max_length - 1 if add_eos else max_length) if truncate else None
    tail = [eos_id] if add_eos else []

    def process_batch(batch):
        texts = [text for text in batch.get(text_field) or [] if isinstance(text, str) and text]
        rows = [row for ids in text_rows.encode_text_ids(tokenizer, texts) if (row := ids[:cap] + tail)]
        lengths = np.fromiter((len(row) for row in rows), np.int32, len(rows))
        offsets = np.zeros(len(rows) + 1, np.int32)
        np.cumsum(lengths, out=offsets[1:])
        if how == "pa":
            input_ids = pa.array(rows, type=pa.list_(pa.int32()))
        else:
            values = np.fromiter(itertools.chain.from_iterable(rows), np.int32, int(offsets[-1]))
            input_ids = pa.ListArray.from_arrays(pa.array(offsets), pa.array(values))
        mask = pa.ListArray.from_arrays(pa.array(offsets), pa.array(np.ones(int(offsets[-1]), np.int8)))
        return pa.table({"input_ids": input_ids, "attention_mask": mask})

    return process_batch


def map_ranges_arrow(ranges, rows, fn, batched):
    """_map_ranges for an Arrow-returning batched fn: the ranges' chunks concatenated in order."""
    return pa.concat_tables([fn(rows[start:end]) for start, end in zip(ranges["start"], ranges["end"], strict=True)])


def table_digest(table: pa.Table) -> str:
    """The kit's content digest, width-agnostic: per row and column, name, length and int64 values."""
    sha = hashlib.sha256()
    cols = []
    for name in ("input_ids", "attention_mask"):
        arr = table.column(name).combine_chunks()
        cols.append((name, arr.offsets.to_numpy(), arr.values.to_numpy().astype("<i8")))
    for row in range(table.num_rows):
        for name, offsets, values in cols:
            s, e = offsets[row], offsets[row + 1]
            sha.update(f"{name}|({e - s},)".encode())
            sha.update(values[s:e].tobytes())
    return sha.hexdigest()


def main():
    sp.warm(Path(TOKDIR))
    sp.warm(Path(PARQUET))
    tokenizer = AutoTokenizer.from_pretrained(TOKDIR, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dataset = load_dataset("parquet", data_files=PARQUET, keep_in_memory=False)["train"]
    ranges = cm._text_balanced_ranges(dataset, "text", WORKERS * cm._RANGES_PER_WORKER)
    share = ranges.shard(num_shards=WORKERS, index=0, contiguous=True)  # datasets' split of the ranges for worker 0
    kwargs = {"max_length": 4096, "text_field": "text", "append_eos": True, "truncate": False}
    if VARIANT in ("today", "gc_off", "gc_freeze"):
        process_batch = text_rows.build_text_batch_processor(tokenizer, **kwargs)
        if VARIANT == "gc_off":  # idea H, form 1: no collection during a batch
            inner = process_batch

            def process_batch(batch):
                gc.disable()
                try:
                    return inner(batch)
                finally:
                    gc.enable()

        fn = functools.partial(cm._map_ranges, rows=dataset, fn=process_batch, batched=True)
        if VARIANT == "gc_freeze":  # idea H, form 2: once per worker, as after the fork
            gc.freeze()
    else:
        how = "pa" if VARIANT == "arrow" else "np"
        fn = functools.partial(
            map_ranges_arrow, rows=dataset, fn=build_arrow_batch_processor(tokenizer, **kwargs, how=how), batched=True
        )
    target = OUT / f"{VARIANT}-{os.getpid()}.arrow"
    gc_runs = []

    def on_gc(phase, info):
        if phase == "start":
            gc_runs.append([info["generation"], time.perf_counter()])
        else:
            gc_runs[-1][1] = time.perf_counter() - gc_runs[-1][1]

    gc.callbacks.append(on_gc)
    t0 = time.perf_counter()
    cpu0 = sp.rusage()
    mapped = share.map(
        fn,
        batched=True,
        batch_size=1,
        remove_columns=["start", "end"],
        cache_file_name=str(target),
        load_from_cache_file=False,
        new_fingerprint="e-share0",
        desc=None,
    )
    map_s = time.perf_counter() - t0
    cpu = sp.rusage() - cpu0
    gc.callbacks.remove(on_gc)
    table = mapped.data.table
    first, last = share[0]["start"], share[-1]["end"]
    result = {
        "variant": VARIANT,
        "gc_collections": {g: sum(1 for r in gc_runs if r[0] == g) for g in (0, 1, 2)},
        "gc_s": {g: round(sum(r[1] for r in gc_runs if r[0] == g), 4) for g in (0, 1, 2)},
        "gc_tracked_objects": len(gc.get_objects()),
        "map_s": round(map_s, 4),
        "map_cpu_s": round(cpu, 4),
        "encode_s": round(encode_s[0], 4),
        "after_encode_s": round(map_s - encode_s[0], 4),
        "ranges": len(share),
        "source_rows": [first, last],
        "rows": mapped.num_rows,
        "tokens": int(pa.compute.sum(pa.compute.list_value_length(table.column("input_ids"))).as_py()),
        "schema": str(table.schema.remove_metadata()),
        "features": str(mapped.features),
        "schema_metadata": hashlib.md5(
            json.dumps(
                {k.decode(): v.decode() for k, v in (table.schema.metadata or {}).items()}, sort_keys=True
            ).encode()
        ).hexdigest(),
        "digest": table_digest(table),
        "file_bytes": target.stat().st_size,
        "file_sha256": hashlib.sha256(target.read_bytes()).hexdigest()[:16],
    }
    target.unlink()
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
