# ruff: noqa: E401, E402, E701, E702, E731, T201, B905, B007, SIM115, C416
import importlib.util
import sys
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

S = sys.argv[1]
# word_split.py exists only in a checkout of 856e2be6, the reverted word split.
spec = importlib.util.spec_from_file_location(
    "ws", Path(__file__).resolve().parents[3] / "halo" / "model_loading" / "word_split.py"
)
ws = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ws)
texts = pq.read_table(f"{S}/data/sample.parquet", columns=["text"]).column("text").to_pylist()
stock = AutoTokenizer.from_pretrained(f"{S}/data/gemma-tok")
split = AutoTokenizer.from_pretrained(f"{S}/data/gemma-tok")
print("installed", ws.install_word_split(split), split.backend_tokenizer.pre_tokenizer.__getstate__())
a = stock(texts, add_special_tokens=False)["input_ids"]
b = split(texts, add_special_tokens=False)["input_ids"]
bad = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
print("docs", len(texts), "tokens", sum(map(len, a)), "mismatches", len(bad), bad[:5])
