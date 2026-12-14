# ruff: noqa: T201
"""Each of the 16 workers' shares of the text map (64 contiguous text-balanced ranges each, as datasets shards the
1,024 ranges at num_proc=16), timed one after another in ONE process, through the text map of the tree at
HALO_TREE. A fresh tokenizer per share, as each worker starts from the parent's unused one.
Usage: worker_shares.py TOKDIR PARQUET"""

import json
import sys
import time
from pathlib import Path

import serial_profile as sp

sys.meta_path.insert(0, sp.HaloFinder)
from datasets import load_dataset  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from halo.data.pipeline import coordinated_map as cm  # noqa: E402
from halo.data.pipeline import text_rows  # noqa: E402

WORKERS = 16
TOKDIR, PARQUET = sys.argv[1], sys.argv[2]
sp.warm(Path(TOKDIR))
sp.warm(Path(PARQUET))
dataset = load_dataset("parquet", data_files=PARQUET, keep_in_memory=False)["train"]
ranges = cm._text_balanced_ranges(dataset, "text", WORKERS * cm._RANGES_PER_WORKER)
out = []
for index in range(WORKERS):
    share = ranges.shard(num_shards=WORKERS, index=index, contiguous=True)
    tokenizer = AutoTokenizer.from_pretrained(TOKDIR)
    fn = text_rows.build_text_batch_processor(tokenizer, 4096, text_field="text", append_eos=True, truncate=False)
    t0 = time.perf_counter()
    c0 = sp.rusage()
    for row in share:
        cm._map_ranges({"start": [row["start"]], "end": [row["end"]]}, rows=dataset, fn=fn, batched=True)
    out.append(
        {
            "worker": index,
            "s": round(time.perf_counter() - t0, 4),
            "cpu_s": round(sp.rusage() - c0, 4),
            "docs": int(share[-1]["end"] - share[0]["start"]),
        }
    )
print(json.dumps(out))
