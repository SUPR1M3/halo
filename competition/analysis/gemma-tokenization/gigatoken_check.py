# ruff: noqa: E401, E702, E731, T201, B905, SIM115
import importlib.util
import statistics
import sys
import time
from pathlib import Path

import gigatoken
import pyarrow.parquet as pq
from transformers import AutoTokenizer

S = sys.argv[1]
D = f"{S}/data/gemma-tok"
# word_split.py exists only in a checkout of 856e2be6, the reverted word split.
spec = importlib.util.spec_from_file_location(
    "ws", Path(__file__).resolve().parents[3] / "halo" / "model_loading" / "word_split.py"
)
ws = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ws)
texts = pq.read_table(f"{S}/data/sample.parquet", columns=["text"]).column("text").to_pylist()
stock = AutoTokenizer.from_pretrained(D)
try:
    giga = gigatoken.Tokenizer(stock).as_hf()
except Exception as e:
    print("gigatoken refuses Gemma 4:", type(e).__name__, e)
    sys.exit()
call = lambda t, x: list(t(x, add_special_tokens=False)["input_ids"])
# 1. bit-identity over all 100k (batched HF reference)
ref = stock(texts, add_special_tokens=False)["input_ids"]
bad = [i for i, x in enumerate(texts) if call(giga, x) != ref[i]]
print(f"gigatoken vs HF stock over {len(texts)} docs: {len(bad)} differ; first {bad[:5]}")
if bad:
    i = bad[0]
    a, b = ref[i], call(giga, texts[i])
    j = (
        next(k for k in range(min(len(a), len(b))) if a[k] != b[k])
        if a[: min(len(a), len(b))] != b[: min(len(a), len(b))]
        else min(len(a), len(b))
    )
    print(
        "  doc",
        i,
        "pos",
        j,
        "hf",
        a[j - 2 : j + 4],
        "giga",
        b[j - 2 : j + 4],
        "text",
        repr(stock.decode(a[max(0, j - 5) : j + 5])),
    )
# 2. speed, per-row calls as Halo's row function makes them, 10k docs, interleaved x3
split = AutoTokenizer.from_pretrained(D)
assert ws.install_word_split(split)
sub = texts[:10_000]
res = {"hf stock": [], "hf + split": [], "gigatoken": []}
for _ in range(3):
    for name, t in (
        ("hf stock", AutoTokenizer.from_pretrained(D)),
        ("hf + split", split),
        ("gigatoken", gigatoken.Tokenizer(AutoTokenizer.from_pretrained(D)).as_hf()),
    ):
        if name == "hf + split":
            t = AutoTokenizer.from_pretrained(D)
            ws.install_word_split(t)
        s = time.process_time()
        [t(x, add_special_tokens=False)["input_ids"] for x in sub]
        res[name].append(time.process_time() - s)
b = statistics.median(res["hf stock"])
for k, v in res.items():
    print(
        f"{k:12s} median {statistics.median(v):6.2f} CPU-s  {[round(x, 2) for x in v]}  x{b / statistics.median(v):.2f}"
    )
# 3. the split on the gigatoken path: build gigatoken from a tokenizer that carries the split
try:
    g2 = gigatoken.Tokenizer(split).as_hf()
    d2 = sum(call(g2, x) != ref[i] for i, x in enumerate(sub))
    print(f"gigatoken built from the split tokenizer: {d2} of {len(sub)} differ from HF stock")
except Exception as e:
    print("gigatoken refuses the split tokenizer:", type(e).__name__, str(e)[:200])
