# ruff: noqa: E401, E402, E701, E702, E731, T201, B905, B007, SIM115, C416
import sys
import time

import pyarrow.parquet as pq
from tokenizers import Regex, Tokenizer, pre_tokenizers

d = sys.argv[1]
texts = pq.read_table(d + "/sample.parquet", columns=["text"]).column("text").to_pylist()
sub = texts[:5000]
base = Tokenizer.from_file(d + "/gemma-tok/tokenizer.json")


def variant(normalizer_off, split):
    t = Tokenizer.from_file(d + "/gemma-tok/tokenizer.json")
    if normalizer_off:
        t.normalizer = None
    if split:
        t.pre_tokenizer = pre_tokenizers.Split(Regex(r"(?<![>▁])▁+"), behavior="merged_with_next")
    return t


def clock(label, f):
    s = time.process_time()
    n = f()
    dt = time.process_time() - s
    print(f"{label:52s} {dt:6.2f} s  {n / dt / 1e3:6.0f}k tok/s")
    return dt


N = sum(len(e.ids) for e in base.encode_batch(sub, add_special_tokens=False))
clock("stock encode", lambda: sum(len(base.encode(x, add_special_tokens=False).ids) for x in sub))
s = time.process_time()
[base.normalizer.normalize_str(x) for x in sub]
print(f"{'  of which normalize_str alone':52s} {time.process_time() - s:6.2f} s")
v1 = variant(True, False)
clock(
    "py replace + no normalizer",
    lambda: sum(len(v1.encode(x.replace(" ", "▁"), add_special_tokens=False).ids) for x in sub),
)
v2 = variant(False, True)
clock("word split", lambda: sum(len(v2.encode(x, add_special_tokens=False).ids) for x in sub))
v3 = variant(True, True)
clock(
    "py replace + no normalizer + word split",
    lambda: sum(len(v3.encode(x.replace(" ", "▁"), add_special_tokens=False).ids) for x in sub),
)
bad = 0
for i in range(0, len(texts), 2000):
    c = texts[i : i + 2000]
    for a, b in zip(
        base.encode_batch(c, add_special_tokens=False),
        v3.encode_batch([x.replace(" ", "▁") for x in c], add_special_tokens=False),
    ):
        bad += a.ids != b.ids
print("documents differing (variant 3 vs stock) over", len(texts), ":", bad)
