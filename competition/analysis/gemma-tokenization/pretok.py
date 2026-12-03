# ruff: noqa: E401, E402, E701, E702, E731, T201, B905, B007, SIM115, C416
import re
import sys
import time

import pyarrow.parquet as pq
from tokenizers import Regex, Tokenizer, pre_tokenizers

S = sys.argv[1]
F = f"{S}/data/gemma-tok/tokenizer.json"
texts = pq.read_table(f"{S}/data/sample.parquet", columns=["text"]).column("text").to_pylist()[:10_000]
ref = Tokenizer.from_file(F)
ref.pre_tokenizer = pre_tokenizers.Sequence(
    [ref.pre_tokenizer, pre_tokenizers.Split(Regex(r"(?<![>▁])▁+"), behavior="merged_with_next")]
)
ref.model._resize_cache(1_000_000)
t = Tokenizer.from_file(F)
t.normalizer = None
t.pre_tokenizer = None
t.model._resize_cache(1_000_000)
CUT = re.compile(r"(?<![>▁])(?=▁)")
s = time.process_time()
a = [ref.encode(x, add_special_tokens=False).ids for x in texts]
ta = time.process_time() - s
s = time.process_time()
b = [
    t.encode([w for w in CUT.split(x.replace(" ", "▁")) if w], is_pretokenized=True, add_special_tokens=False).ids
    for x in texts
]
tb = time.process_time() - s
s = time.process_time()
[[w for w in CUT.split(x.replace(" ", "▁")) if w] for x in texts]
tc = time.process_time() - s
print(
    f"in-tokenizer split {ta:.2f}s; python split + is_pretokenized {tb:.2f}s (python split alone {tc:.2f}s); identical={a == b}"
)
