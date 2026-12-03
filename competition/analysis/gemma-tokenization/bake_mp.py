# ruff: noqa: T201
"""The data-processing row's bake on this host: stage_mp.py's tokenize stage (tokenizer and sample loads, map,
rejection filter), then Halo's coordinated_pack (TRL's bfd packer over 1000-row batches across the workers, no
attention_mask), the artifact saved with save_to_disk and read back, as the kit's clock runs. Prints one JSON line with
input rows/s and the kit's digest over the packed columns. One variant per fresh process.
Usage: bake_mp.py DATA_DIR VARIANT NUM_PROC [--tokenizer=DIR]; VARIANT as in stage_mp.py."""

import functools
import hashlib
import json
import resource
import sys
import tempfile
import time
from pathlib import Path

import datasets
import pyarrow as pa
from datasets import Dataset, DatasetDict, load_dataset, load_from_disk
from stage_mp import (
    MAX_LENGTH,
    WORD_SPLIT_COMMIT,
    PickledOnce,
    _load_halo_module,
    build_text_row_processor,
    digest_rows,
    is_valid_example,
)
from transformers import AutoTokenizer
from trl.data_utils import _pack_bfd

# Halo's _PACK_BATCH_ROWS: datasets' default map batch size, which TRL's pack_dataset packs as one unit.
PACK_BATCH_ROWS = 1000
PACKED_COLUMNS = ("input_ids", "seq_lengths")


def _pack_batches(batch_starts: pa.Table, rows: Dataset, seq_length: int) -> pa.Table:
    """As Halo's _pack_batches with the bfd strategy."""
    packer = functools.partial(_pack_bfd, on_seq_length_overflow="truncate")
    starts = batch_starts.column("batch_start").to_pylist()
    return pa.concat_tables([packer(rows[start : start + PACK_BATCH_ROWS], seq_length) for start in starts])


def run(data_dir: str, variant: str, num_proc: int, tokenizer: str) -> dict:
    cache = tempfile.mkdtemp(dir=data_dir)
    datasets.config.HF_DATASETS_CACHE = Path(cache)
    datasets.disable_progress_bars()
    flags = set(variant.split("+")) - {"stock"}
    assert not flags - {"split", "arrow", "cpickle", "pyreplace"}, flags
    began = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(f"{data_dir}/{tokenizer}")
    dumps = None
    if "cpickle" in flags:
        dumps = _load_halo_module(
            "map_callable_pickler", "halo/data/pipeline/map_callable_pickler.py"
        ).pickle_map_callable
    if "split" in flags:
        _load_halo_module("word_split", "halo/model_loading/word_split.py", WORD_SPLIT_COMMIT).install_word_split(tok)
    ds = load_dataset("parquet", data_files=f"{data_dir}/sample.parquet", cache_dir=cache)["train"]
    prepare, hoisted = None, None
    if "pyreplace" in flags:
        hoisted = _load_halo_module("literal_normalizer", "halo/model_loading/literal_normalizer.py")
        hoisted = hoisted.literal_normalizer_in_python(tok)
        prepare = hoisted.__enter__()
    fn = PickledOnce(build_text_row_processor(tok, MAX_LENGTH, truncate=False, prepare=prepare), dumps)
    mapped = ds.map(fn, remove_columns=ds.column_names, num_proc=num_proc, cache_file_name=f"{cache}/map.arrow")
    if hoisted is not None:
        hoisted.__exit__(None, None, None)  # as tokenize_dataset: the normalizer is back once the map ends
    if "arrow" in flags:
        rejected_rows = _load_halo_module("rejected_rows", "halo/data/pipeline/rejected_rows.py")
        predicate = PickledOnce(functools.partial(rejected_rows.valid_token_rows, filter_field="input_ids"), dumps)
        kept = (
            mapped.with_format("arrow")
            .filter(predicate, batched=True, num_proc=num_proc, cache_file_name=f"{cache}/filter.arrow")
            .with_format(None)
        )
    else:
        kept = mapped.filter(
            PickledOnce(is_valid_example, dumps), num_proc=num_proc, cache_file_name=f"{cache}/filter.arrow"
        )
    tokenized = time.perf_counter()
    documents = kept.remove_columns("attention_mask")
    batch_starts = Dataset.from_dict({"batch_start": list(range(0, len(kept), PACK_BATCH_ROWS))})
    pack = PickledOnce(
        functools.partial(_pack_batches, rows=documents.with_format("arrow"), seq_length=MAX_LENGTH), dumps
    )
    packed = batch_starts.with_format("arrow").map(
        pack,
        batched=True,
        batch_size=1,
        remove_columns=["batch_start"],
        num_proc=min(num_proc, len(batch_starts)),
        cache_file_name=f"{cache}/pack.arrow",
    )
    packed_at = time.perf_counter()
    output = f"{cache}/prepared"
    DatasetDict({"train": packed.with_format(None)}).save_to_disk(output)
    train = load_from_disk(output)["train"]
    ended = time.perf_counter()
    kit = digest_rows(train, PACKED_COLUMNS)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    seconds = ended - began
    return {
        "variant": variant,
        "tokenizer": tokenizer,
        "num_proc": num_proc,
        "total_s": round(seconds, 3),
        "seconds": {
            "tokenize": round(tokenized - began, 3),
            "pack": round(packed_at - tokenized, 3),
            "save_and_read": round(ended - packed_at, 3),
        },
        "input_rows": len(ds),
        "rows_per_s": round(len(ds) / seconds, 1),
        "output_rows": kit["rows"],
        "output_tokens": kit["tokens"],
        "workers_cpu_s": round(children.ru_utime + children.ru_stime, 2),
        "normalizer_in_python": prepare is not None,
        "kit_content_sha256": kit["content_sha256"][:16],
        "kit_batch_digests_sha256": hashlib.sha256(json.dumps(kit["batch_digests"]).encode()).hexdigest()[:16],
    }


if __name__ == "__main__":
    data_dir, variant, num_proc = sys.argv[1], sys.argv[2], int(sys.argv[3])
    tokenizer_dir = next((arg.split("=", 1)[1] for arg in sys.argv if arg.startswith("--tokenizer=")), "gemma-tok")
    print(json.dumps(run(data_dir, variant, num_proc, tokenizer_dir)))
