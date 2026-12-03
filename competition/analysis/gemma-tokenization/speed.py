# ruff: noqa: E401, E402, E701, E702, E731, T201, B905, B007, SIM115, C416
import statistics
import sys
import time

import pyarrow.parquet as pq
from tokenizers import Regex, Tokenizer, pre_tokenizers

S = sys.argv[1]
TOK = f"{S}/data/gemma-tok/tokenizer.json"
texts = pq.read_table(f"{S}/data/sample.parquet", columns=["text"]).column("text").to_pylist()[:10_000]
base = Tokenizer.from_file(TOK)
split = Tokenizer.from_file(TOK)
split.pre_tokenizer = pre_tokenizers.Split(Regex(r"(?<![>▁])▁+"), behavior="merged_with_next")
fresh = lambda: Tokenizer.from_file(TOK)
res = {"base": [], "split": []}
for r in range(4):
    for name in ("base", "split"):
        t = Tokenizer.from_file(TOK)  # fresh tokenizer each run: empty word cache, like a new worker
        if name == "split":
            t.pre_tokenizer = split.pre_tokenizer
        t0 = time.perf_counter()
        t.encode_batch_fast(texts, add_special_tokens=False)
        res[name].append(time.perf_counter() - t0)
for k, v in res.items():
    print(k, [f"{x:.2f}" for x in v], "median", f"{statistics.median(v):.2f}s")
