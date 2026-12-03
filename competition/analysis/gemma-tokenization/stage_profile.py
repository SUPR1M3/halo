# ruff: noqa: E401, E402, E701, E702, E731, T201, B905, B007, SIM115, C416
"""Faithful single-process copy of Halo's text-mode tokenize stage (tokenize_dataset) for profiling."""

import cProfile
import os
import pstats
import sys
import tempfile
import time

d, rows = sys.argv[1], int(sys.argv[2])
os.environ["HF_DATASETS_CACHE"] = tempfile.mkdtemp(dir=d)
import datasets
from datasets import load_dataset
from transformers import AutoTokenizer

datasets.disable_progress_bars()


# --- verbatim from halo/data/pipeline/text_rows.py build_text_row_processor ---
def build_text_row_processor(tokenizer, max_length, text_field="text", append_eos=True, truncate=True):
    eos_id = tokenizer.eos_token_id

    def process_row(row):
        text = row.get(text_field)
        if not isinstance(text, str) or not text:
            return {"input_ids": [0], "attention_mask": [0]}
        ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        add_eos = append_eos and eos_id is not None
        if truncate:
            cap = max_length - 1 if add_eos else max_length
            if len(ids) > cap:
                ids = ids[:cap]
        if add_eos:
            ids = ids + [eos_id]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    return process_row


# --- verbatim from halo/data/pipeline/rejected_rows.py ---
def is_content_bearing(value):
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        if not value:
            return False
        if all(isinstance(item, dict) and ("role" in item or "content" in item) for item in value):
            return any(is_content_bearing(item.get("content")) for item in value)
        if all(isinstance(item, dict) and item.get("type") == "text" for item in value):
            return any(is_content_bearing(item.get("text")) for item in value)
    return True


def is_valid_example(row, filter_field="input_ids"):
    if not is_content_bearing(row.get(filter_field)):
        return False
    mask = row.get("attention_mask")
    return mask is None or any(mask)


timings = {}


def clock(name, fn):
    t = time.perf_counter()
    out = fn()
    timings[name] = time.perf_counter() - t
    return out


tok = clock("tokenizer load", lambda: AutoTokenizer.from_pretrained(d + "/gemma-tok"))
ds = clock(
    "sample load (parquet->arrow cache)",
    lambda: load_dataset("parquet", data_files=d + "/sample.parquet")["train"].select(range(rows)),
)
prof = cProfile.Profile()
prof.enable()
mapped = clock(
    "map: tokenize rows",
    lambda: ds.map(build_text_row_processor(tok, 4096, truncate=False), remove_columns=ds.column_names),
)
kept = clock("filter: is_valid_example", lambda: mapped.filter(is_valid_example))
prof.disable()
ntok = sum(len(x) for x in kept.with_format("arrow")["input_ids"].to_pylist()) if rows <= 20000 else None
for k, v in timings.items():
    print(f"{k:40s} {v:7.2f} s")
print("tokens", ntok, "features", mapped.features)
st = pstats.Stats(prof)
st.sort_stats("tottime").print_stats(18)
