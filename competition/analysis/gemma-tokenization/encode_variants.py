# ruff: noqa: E401, E402, E701, E702, E731, T201, B905, B007, SIM115, C416
import hashlib
import sys
import time

import pyarrow.parquet as pq
from tokenizers import Regex, pre_tokenizers
from transformers import AutoTokenizer

S, variant = sys.argv[1], sys.argv[2]
texts = pq.read_table(f"{S}/data/sample.parquet", columns=["text"]).column("text").to_pylist()[:10_000]
t = AutoTokenizer.from_pretrained(f"{S}/data/gemma-tok")
b = t.backend_tokenizer
if "split" in variant:
    b.pre_tokenizer = pre_tokenizers.Sequence(
        [b.pre_tokenizer, pre_tokenizers.Split(Regex(r"(?<![>▁])▁+"), behavior="merged_with_next")]
    )
if "cache" in variant:
    b.model._resize_cache(1_000_000)
if "nonorm" in variant:
    b.normalizer = None
    texts = [x.replace(" ", "▁") for x in texts]
if "direct" in variant:
    f = lambda x: b.encode(x, add_special_tokens=False).ids
else:
    f = lambda x: t(x, add_special_tokens=False, truncation=False)["input_ids"]
s = time.process_time()
out = [f(x) for x in texts]
dt = time.process_time() - s
h = hashlib.sha256(repr(out).encode()).hexdigest()[:12]
print(variant, f"{dt:.3f}", h)
