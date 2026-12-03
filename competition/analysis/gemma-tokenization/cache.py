# ruff: noqa: E401, E402, E701, E702, E731, T201, B905, B007, SIM115, C416
import resource
import sys
import time

import pyarrow.parquet as pq
from tokenizers import Regex, Tokenizer, pre_tokenizers

S, cap = sys.argv[1], int(sys.argv[2])
texts = pq.read_table(f"{S}/data/sample.parquet", columns=["text"]).column("text").to_pylist()[:6250]
t = Tokenizer.from_file(f"{S}/data/gemma-tok/tokenizer.json")
t.pre_tokenizer = pre_tokenizers.Sequence(
    [t.pre_tokenizer, pre_tokenizers.Split(Regex(r"(?<![>▁])▁+"), behavior="merged_with_next")]
)
if cap:
    t.model._resize_cache(cap)
r0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
s = time.process_time()
[t.encode(x, add_special_tokens=False).ids for x in texts]
dt = time.process_time() - s
print(
    cap, f"{dt:.2f}s", f"peak RSS growth {(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - r0) / 2**20:.0f} MiB"
)
