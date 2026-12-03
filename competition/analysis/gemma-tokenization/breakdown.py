# ruff: noqa: E401, E402, E701, E702, E731, T201, B905, B007, SIM115, C416
import sys
import time

import pyarrow.parquet as pq
from tokenizers import Regex, Tokenizer, models, pre_tokenizers

S = sys.argv[1]
F = f"{S}/data/gemma-tok/tokenizer.json"
texts = pq.read_table(f"{S}/data/sample.parquet", columns=["text"]).column("text").to_pylist()[:10_000]
REPL = [x.replace(" ", "▁") for x in texts]
SPLIT = pre_tokenizers.Split(Regex(r"(?<![>▁])▁+"), behavior="merged_with_next")


def mk(split=True, nonorm=False, wordlevel=False, nopre=False):
    t = Tokenizer.from_file(F)
    if split:
        t.pre_tokenizer = pre_tokenizers.Sequence([t.pre_tokenizer, SPLIT])
    if nopre:
        t.pre_tokenizer = None
    if nonorm:
        t.normalizer = None
    if wordlevel:
        t.model = models.WordLevel(t.get_vocab(), unk_token="<unk>")
    else:
        t.model._resize_cache(1_000_000)
    return t


def run(t, xs):
    s = time.process_time()
    [t.encode(x, add_special_tokens=False).ids for x in xs]
    return time.process_time() - s


r = {}
t = mk()
r["split+cache, cold cache"] = run(t, texts)
r["split+cache, warm cache (2nd pass)"] = run(t, texts)
r["split, nonorm (pre-replaced)"] = run(mk(nonorm=True), REPL)
r["WordLevel model, split, normalizer (no BPE)"] = run(mk(wordlevel=True), texts)
r["WordLevel model, split, no normalizer"] = run(mk(wordlevel=True, nonorm=True), REPL)
r["WordLevel model, no pretok, no normalizer"] = run(mk(wordlevel=True, nonorm=True, nopre=True), REPL)
s = time.process_time()
[x.replace(" ", "▁") for x in texts]
r["python str.replace"] = time.process_time() - s
for k, v in r.items():
    print(f"{k:48s} {v:6.2f}s")
