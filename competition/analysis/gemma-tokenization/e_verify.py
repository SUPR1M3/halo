# ruff: noqa: T201
"""Idea E check: the text map's written file at HALO_TREE, for one tokenizer, over the first ROWS rows of the sample,
balanced (one worker's ranges map, as a worker runs it) and non-balanced (dataset.map, batched, datasets' default
batch size), truncation on and off at max_length 64 and at 4096. Single process. Prints one JSON line per case.
Usage: e_verify.py TOKDIR PARQUET OUTDIR ROWS"""

import functools
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import serial_profile as sp  # noqa: E402
from datasets import load_dataset  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

sys.meta_path.insert(0, sp.HaloFinder)
from halo.data.pipeline import coordinated_map as cm  # noqa: E402
from halo.data.pipeline.text_rows import build_text_batch_processor  # noqa: E402

TOKDIR, PARQUET, OUT, ROWS = sys.argv[1], sys.argv[2], Path(sys.argv[3]), int(sys.argv[4])


def main():
    tokenizer = AutoTokenizer.from_pretrained(TOKDIR, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    rows = load_dataset("parquet", data_files=PARQUET, keep_in_memory=False)["train"].select(range(ROWS))
    rows = rows.flatten_indices()
    for max_length in (64, 4096):
        for truncate in (True, False):
            fn = build_text_batch_processor(
                tokenizer, max_length, text_field="text", append_eos=True, truncate=truncate
            )
            for path in ("balanced", "plain"):
                target = OUT / f"{path}-{max_length}-{truncate}.arrow"
                if path == "balanced":
                    ranges = cm._text_balanced_ranges(rows, "text", 4 * cm._RANGES_PER_WORKER)
                    mapped = ranges.map(
                        functools.partial(cm._map_ranges, rows=rows, fn=fn, batched=True),
                        batched=True,
                        batch_size=1,
                        remove_columns=["start", "end"],
                        cache_file_name=str(target),
                        load_from_cache_file=False,
                        new_fingerprint="e-verify",
                    )
                else:
                    mapped = rows.map(
                        fn,
                        batched=True,
                        remove_columns=list(rows.column_names),
                        cache_file_name=str(target),
                        load_from_cache_file=False,
                        new_fingerprint="e-verify",
                    )
                table = mapped.data.table
                print(
                    json.dumps(
                        {
                            "tok": Path(TOKDIR).name,
                            "path": path,
                            "max_length": max_length,
                            "truncate": truncate,
                            "rows": mapped.num_rows,
                            "tokens": sum(len(r) for r in table.column("input_ids").to_pylist()),
                            "schema": str(table.schema),
                            "features": str(mapped.features),
                            "ids_sha": hashlib.sha256(
                                json.dumps(table.column("input_ids").to_pylist()).encode()
                            ).hexdigest(),
                            "file_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                            "file_bytes": target.stat().st_size,
                        }
                    ),
                    flush=True,
                )
                target.unlink()


if __name__ == "__main__":
    main()
