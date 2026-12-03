# ruff: noqa: T201
"""Whether datasets' fingerprint of the tokenize map's output is stable across launches today, as the kit runs them:
each launch copies the sample into a fresh directory (input/ under each repeat). Prints, for one launch, the loaded
sample's fingerprint and the map's output fingerprint, with the callable pickled as Halo's _PickledOnceCallable does
(dill, through multiprocess's ForkingPickler) and, for comparison, with the C pickler wherever it accepts the captures.
Usage: fingerprint_check.py DATA_DIR {same-file,fresh-copy}"""

import json
import pickle
import shutil
import sys
import tempfile
import time
from pathlib import Path

import datasets
from datasets import load_dataset
from datasets.fingerprint import update_fingerprint
from multiprocess.reduction import ForkingPickler
from stage_mp import MAX_LENGTH, build_text_row_processor
from transformers import AutoTokenizer


def _load(payload):
    return ForkingPickler.loads(payload)


class DillPayload:
    def __init__(self, fn):
        self._fn = fn

    def __reduce__(self):
        return _load, (bytes(ForkingPickler.dumps(self._fn)),)


def main(data_dir: str, mode: str) -> None:
    datasets.disable_progress_bars()
    cache = tempfile.mkdtemp(dir=data_dir)
    sample = Path(f"{data_dir}/sample.parquet")
    if mode == "fresh-copy":
        sample = Path(shutil.copy(sample, Path(cache) / "sample.parquet"))
    tok = AutoTokenizer.from_pretrained(f"{data_dir}/gemma-tok")
    ds = load_dataset("parquet", data_files=str(sample), cache_dir=cache)["train"]
    fn = build_text_row_processor(tok, MAX_LENGTH, truncate=False)
    began = time.perf_counter()
    dill_fp = update_fingerprint(ds._fingerprint, ds.map, {"function": DillPayload(fn)})
    dill_s = time.perf_counter() - began
    c_bytes = pickle.dumps(tok, protocol=pickle.HIGHEST_PROTOCOL)
    print(
        json.dumps(
            {
                "mode": mode,
                "sample_fingerprint": ds._fingerprint,
                "map_fingerprint_dill": dill_fp,
                "dill_hash_s": round(dill_s, 2),
                "tokenizer_c_pickle_sha_prefix": datasets.fingerprint.Hasher.hash_bytes(c_bytes)[:12],
            }
        )
    )
    shutil.rmtree(cache)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
