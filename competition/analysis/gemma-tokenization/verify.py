# ruff: noqa: E401, E402, E701, E702, E731, T201, B905, B007, SIM115, C416
import collections
import json
import re
import sys
import time

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Regex, Tokenizer, pre_tokenizers

S = sys.argv[1]
TOK = f"{S}/data/gemma-tok/tokenizer.json"
texts = pq.read_table(f"{S}/data/sample.parquet", columns=["text"]).column("text").to_pylist()[:100_000]
base = Tokenizer.from_file(TOK)
step = sys.argv[2]

if step == "1":
    for i in (0, 1, 2):
        t = texts[i][:160]
        norm = base.normalizer.normalize_str(t)
        pts = base.pre_tokenizer.pre_tokenize_str(norm)
        print(f"--- row {i}: {len(texts[i])} chars; raw[:160]={t!r}")
        print(f"pre-tokens after normalizer on first 160 chars: {len(pts)}  -> {[p[0][:40] + '…' for p in pts]}")
        full = base.pre_tokenizer.pre_tokenize_str(base.normalizer.normalize_str(texts[i]))
        print(f"full doc: {len(full)} pre-token(s), span {full[0][1]} (doc len {len(texts[i])})")
        enc = base.encode(texts[i], add_special_tokens=False)
        print(f"distinct word_ids over {len(enc.ids)} tokens: {sorted(set(enc.word_ids))}")
    n = sum(len(base.pre_tokenizer.pre_tokenize_str(base.normalizer.normalize_str(t))) == 1 for t in texts[:2000])
    print(f"\nfirst 2000 docs with exactly one pre-token: {n}/2000")

elif step == "2":
    lens, secs = [], []
    for t in texts:
        t0 = time.perf_counter()
        base.encode(t, add_special_tokens=False)
        secs.append(time.perf_counter() - t0)
        lens.append(len(t))
    lens, secs = np.array(lens), np.array(secs)
    np.save(f"{S}/verify/len_secs.npy", np.stack([lens, secs]))
    edges = [0, 500, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 10**9]
    print("bucket(chars)        docs   mean_len   chars/s     us/char")
    for a, b in zip(edges, edges[1:]):
        m = (lens >= a) & (lens < b)
        if m.sum():
            cps = lens[m].sum() / secs[m].sum()
            print(
                f"{a:>7}-{b if b < 10**9 else 'inf':>7}  {m.sum():>7}  {lens[m].mean():>9.0f}  {cps:>9.0f}  {1e6 / cps:>8.3f}"
            )
    sl = np.polyfit(np.log(lens[lens > 200]), np.log(secs[lens > 200]), 1)[0]
    print(f"log-log slope of time vs length (docs >200 chars): {sl:.3f}  (1.0 = linear)")

elif step == "3":
    d = json.load(open(TOK))
    vocab = d["model"]["vocab"]
    merges = d["model"]["merges"]
    W = "▁"
    cats = collections.defaultdict(list)
    for tok in vocab:
        if W not in tok[1:]:
            continue
        if set(tok) == {W}:
            cats["A: only ▁ (a run of ▁)"].append(tok)
            continue
        lead = len(tok) - len(tok.lstrip(W))
        rest = tok[lead:]
        if W not in rest:
            cats["B: leading ▁-run (len>=2) then no more ▁"].append(tok)
            continue
        # ▁ after a non-▁ character somewhere
        prev = {tok[i - 1] for i in range(1, len(tok)) if tok[i] == W and tok[i - 1] != W}
        if prev <= {">"}:
            cats["C1: ▁ after a non-▁ char, that char is always '>'"].append(tok)
        else:
            cats["C2: ▁ after any other non-▁ char"].append(tok)
    for k in sorted(cats):
        v = cats[k]
        print(f"{k}: {len(v)}   e.g. {[x for x in v[:8]]}")
    added = [a["content"] for a in d["added_tokens"] if W in a["content"][1:]]
    print("added tokens with inner ▁:", added)
    bad = [m for m in merges if re.search(r"[^▁>]▁", (m[0] + m[1]) if isinstance(m, list) else m.replace(" ", "", 1))]
    gt = [m for m in merges if re.search(r">▁", (m[0] + m[1]) if isinstance(m, list) else m.replace(" ", "", 1))]
    print(
        f"merges total {len(merges)}; merges whose result contains [^▁>]▁: {len(bad)}; containing '>▁': {len(gt)} {gt[:5]}"
    )
    trail = [t for t in vocab if t.endswith(W) and t.strip(W) and not t.startswith(">")]
    print("tokens ending in ▁ after non-▁ content:", len(trail), trail[:10])

elif step == "5":
    split = Tokenizer.from_file(TOK)
    split.pre_tokenizer = pre_tokenizers.Split(Regex(r"(?<![>▁])▁+"), behavior="merged_with_next")
    t0 = time.perf_counter()
    a = base.encode_batch_fast(texts, add_special_tokens=False)
    ta = time.perf_counter() - t0
    t0 = time.perf_counter()
    b = split.encode_batch_fast(texts, add_special_tokens=False)
    tb = time.perf_counter() - t0
    mism = [i for i, (x, y) in enumerate(zip(a, b)) if x.ids != y.ids]
    ntok = sum(len(x.ids) for x in a)
    print(f"docs {len(texts)}, tokens base {ntok}, split {sum(len(y.ids) for y in b)}")
    print(f"mismatching docs: {len(mism)}")
    for i in mism[:5]:
        x, y = a[i].ids, b[i].ids
        j = next(k for k in range(min(len(x), len(y)) + 1) if k >= min(len(x), len(y)) or x[k] != y[k])
        print(i, j, x[j - 3 : j + 5], y[j - 3 : j + 5])
    print(
        f"encode_batch (8 threads): base {ta:.1f}s ({ntok / ta / 1e6:.2f}M tok/s), split {tb:.1f}s ({ntok / tb / 1e6:.2f}M tok/s)"
    )
    # also check through transformers' fast-tokenizer call path on a subset
    from transformers import AutoTokenizer

    hf = AutoTokenizer.from_pretrained(f"{S}/data/gemma-tok")
    sub = range(0, 100_000, 50)
    ok = all(hf(texts[i], add_special_tokens=False, truncation=False)["input_ids"] == a[i].ids for i in sub)
    print(f"transformers tokenizer(text) == raw Tokenizer.encode on {len(sub)} docs: {ok}")
