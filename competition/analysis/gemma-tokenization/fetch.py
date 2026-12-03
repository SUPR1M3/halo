# ruff: noqa: E401, E402, E701, E702, E731, T201, B905, B007, SIM115, C416
import hashlib
import sys

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, snapshot_download

data = sys.argv[1]
snapshot_download(
    "google/gemma-4-26B-A4B-it",
    revision="4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
    allow_patterns=["tokenizer*", "special_tokens_map.json", "config.json", "generation_config.json", "*.jinja"],
    local_dir=f"{data}/gemma-tok",
)
with HfFileSystem().open(
    "datasets/HuggingFaceFW/fineweb-edu@87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT/000_00000.parquet", "rb"
) as h:
    pf = pq.ParquetFile(h)
    groups, held = [], 0
    while held < 100_000:
        held += pf.metadata.row_group(len(groups)).num_rows
        groups.append(len(groups))
    table = pf.read_row_groups(groups, columns=["id", "text"]).slice(0, 100_000)
pq.write_table(table, f"{data}/sample.parquet")
sha = hashlib.sha256()
for t in table.column("text").to_pylist():
    e = t.encode()
    sha.update(len(e).to_bytes(8, "little"))
    sha.update(e)
print("text_sha256", sha.hexdigest())
print("expected    387c4828c71b4461d730216b73216f3bd748445a3dada02bd49e5a1d554933c5")
