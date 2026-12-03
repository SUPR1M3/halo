# ruff: noqa: E401, E402, E701, E702, E731, T201, B905, B007, SIM115, C416
import hashlib
import sys
import time

import pyarrow.parquet as pq
from tokenizers import Regex, Tokenizer, pre_tokenizers

d = sys.argv[1]
base = Tokenizer.from_file(d + "/gemma-tok/tokenizer.json")
fast = Tokenizer.from_file(d + "/gemma-tok/tokenizer.json")
fast.pre_tokenizer = pre_tokenizers.Split(Regex(r"(?<![>▁])▁+"), behavior="merged_with_next")
texts = pq.read_table(d + "/sample.parquet", columns=["text"]).column("text").to_pylist()
print("word count check:", fast.encode("The quick  brown >▁</ fox", add_special_tokens=False).tokens)


def run(tok, docs):
    sha, n = hashlib.sha256(), 0
    t = time.perf_counter()
    for x in docs:
        ids = tok.encode(x, add_special_tokens=False).ids
        n += len(ids)
        sha.update(len(ids).to_bytes(8, "little"))
        sha.update(b"".join(i.to_bytes(4, "little") for i in ids))
    return time.perf_counter() - t, n, sha.hexdigest()


sub = texts[:5000]
for name, tok in (("stock", base), ("split", fast)):
    dt, n, h = run(tok, sub)
    print(f"{name}: {n} tok in {dt:.2f}s = {n / dt / 1e3:.0f}k tok/s  sha {h[:16]}")
# exhaustive identity over the whole sample, batched for speed (both sides identical treatment)
mism = 0
for i in range(0, len(texts), 2000):
    chunk = texts[i : i + 2000]
    a = base.encode_batch(chunk, add_special_tokens=False)
    b = fast.encode_batch(chunk, add_special_tokens=False)
    for j, (x, y) in enumerate(zip(a, b)):
        if x.ids != y.ids:
            mism += 1
            if mism <= 3:
                print("MISMATCH doc", i + j)
print("documents differing over all", len(texts), ":", mism)
