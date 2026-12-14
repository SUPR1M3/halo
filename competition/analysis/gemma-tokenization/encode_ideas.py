# ruff: noqa: T201
"""Encode ideas on top of E: one worker's share of the Gemma 4 row (the first 64 of 16 x 64 balanced ranges), mapped as
the worker maps it with Halo's code at HALO_TREE, after changing how the backend encodes. Single process.
Usage: encode_ideas.py VARIANT TOKDIR PARQUET OUTDIR [ROWS_LIMIT]
  stock        E as built
  split        the exact word split of 856e2be6 appended to the pre-tokenizer for the map
  split_cache  split, and the BPE word cache resized to 65,536 entries
  pyreplace    the normalizer's " " -> "▁" done by str.replace in Python, the backend's normalizer set to None
  pyreplace_split   both
Prints one JSON line: map, encode and CPU seconds, the kit's digest of the output and the file's sha256."""

import functools
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import pyarrow as pa  # noqa: E402
import serial_profile as sp  # noqa: E402
from datasets import load_dataset  # noqa: E402
from tokenizers import Regex, pre_tokenizers  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

sys.meta_path.insert(0, sp.HaloFinder)
from halo.data.pipeline import coordinated_map as cm  # noqa: E402
from halo.data.pipeline import text_rows  # noqa: E402

VARIANT, TOKDIR, PARQUET, OUT = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4])
WORKERS = 16
MARKER = "▁"
encode_s = [0.0]
text_rows_encode = text_rows.encode_text_ids


def split_pattern(backend) -> str:
    """856e2be6's resolve_word_split_pattern: cut before a run of the marker unless a vocabulary token joins it to
    the previous character."""
    vocab = backend.get_vocab(with_added_tokens=False)
    joined = {
        token[i - 1]
        for token in vocab
        if MARKER in token[1:]
        for i in range(1, len(token))
        if token[i] == MARKER and token[i - 1] != MARKER
    }
    kept = "".join(f"\\x{{{ord(char):x}}}" for char in sorted({MARKER, *joined}))
    return f"(?<![{kept}]){MARKER}+"


def timed_encode(tokenizer, texts, *plan):
    t0 = time.perf_counter()
    if VARIANT.startswith("pyreplace"):
        texts = [text.replace(" ", MARKER) for text in texts]
    if VARIANT == "pyreplace_split_cache_batch":  # resized for the batch, back to the default after it
        tokenizer.backend_tokenizer.model._resize_cache(65536)
        try:
            out = text_rows_encode(tokenizer, texts, *plan)
        finally:
            tokenizer.backend_tokenizer.model._resize_cache(10000)
        encode_s[0] += time.perf_counter() - t0
        return out
    out = text_rows_encode(tokenizer, texts, *plan)
    encode_s[0] += time.perf_counter() - t0
    return out


text_rows.encode_text_ids = timed_encode


def table_digest(table: pa.Table) -> str:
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
    backend = tokenizer.backend_tokenizer
    if "split" in VARIANT:
        split = pre_tokenizers.Split(Regex(split_pattern(backend)), behavior="merged_with_next")
        stock = backend.pre_tokenizer
        backend.pre_tokenizer = split if stock is None else pre_tokenizers.Sequence([stock, split])
    if VARIANT in ("split_cache", "pyreplace_split_cache"):
        backend.model._resize_cache(65536)
    if VARIANT.startswith("pyreplace"):
        backend.normalizer = None
    dataset = load_dataset("parquet", data_files=PARQUET, keep_in_memory=False)["train"]
    ranges = cm._text_balanced_ranges(dataset, "text", WORKERS * cm._RANGES_PER_WORKER)
    # With a fifth argument, every range: the whole sample, for the ids check.
    share = ranges if len(sys.argv) > 5 else ranges.shard(num_shards=WORKERS, index=0, contiguous=True)
    fn = functools.partial(
        cm._map_ranges,
        rows=dataset,
        fn=text_rows.build_text_batch_processor(tokenizer, 4096, text_field="text", append_eos=True, truncate=False),
        batched=True,
    )
    target = OUT / f"{VARIANT}-{os.getpid()}.arrow"
    t0, cpu0 = time.perf_counter(), sp.rusage()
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
    map_s, cpu = time.perf_counter() - t0, sp.rusage() - cpu0
    table = mapped.data.table
    print(
        json.dumps(
            {
                "variant": VARIANT,
                "whole_sample": len(sys.argv) > 5,
                "map_s": round(map_s, 4),
                "map_cpu_s": round(cpu, 4),
                "encode_s": round(encode_s[0], 4),
                "rows": mapped.num_rows,
                "tokens": int(pa.compute.sum(pa.compute.list_value_length(table.column("input_ids"))).as_py()),
                "digest": table_digest(table),
                "file_sha256": hashlib.sha256(target.read_bytes()).hexdigest()[:16],
            }
        ),
        flush=True,
    )
    target.unlink()


if __name__ == "__main__":
    main()
