# ruff: noqa: T201
"""Inside a forked map worker of Halo's own text tokenize path, what TOKENIZERS_PARALLELISM the worker sees and how many
threads spend CPU while its first batch is encoded (per-thread CPU ticks from /proc/self/task). A control process
encodes the same documents with TOKENIZERS_PARALLELISM=true, to show the probe sees Rust's thread pool when it runs.
Run from a head checkout (it imports that checkout's halo). Usage: thread_probe.py DATA_DIR OUT_JSON [--control]"""

import json
import os
import sys
import time
from pathlib import Path

TICKS = os.sysconf("SC_CLK_TCK")


def thread_ticks() -> dict[str, int]:
    """utime + stime per thread of this process."""
    ticks = {}
    for task in Path("/proc/self/task").iterdir():
        try:
            fields = (task / "stat").read_text().rsplit(")", 1)[1].split()
        except OSError:
            continue
        ticks[task.name] = int(fields[11]) + int(fields[12])
    return ticks


def measured(encode, *args) -> tuple[object, dict]:
    before, wall0, cpu0 = thread_ticks(), time.perf_counter(), time.process_time()
    result = encode(*args)
    after, wall, cpu = thread_ticks(), time.perf_counter() - wall0, time.process_time() - cpu0
    busy = {tid: after[tid] - before.get(tid, 0) for tid in after if after[tid] - before.get(tid, 0) > 1}
    return result, {
        "pid": os.getpid(),
        "TOKENIZERS_PARALLELISM": os.environ.get("TOKENIZERS_PARALLELISM"),
        "RAYON_NUM_THREADS": os.environ.get("RAYON_NUM_THREADS"),
        "threads_in_process": len(after),
        "threads_with_cpu": len(busy),
        "cpu_s_by_thread": sorted((round(t / TICKS, 2) for t in busy.values()), reverse=True),
        "wall_s": round(wall, 3),
        "cpu_s": round(cpu, 3),
        "cpu_over_wall": round(cpu / wall, 2) if wall else None,
    }


def control(data: Path, out: Path) -> None:
    import pyarrow.parquet as pq  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    texts = pq.read_table(data / "sample.parquet", columns=["text"]).column("text").to_pylist()[:400]
    backend = AutoTokenizer.from_pretrained(data / "gemma-tok").backend_tokenizer
    _, record = measured(lambda t: backend.encode_batch_fast(t, add_special_tokens=False), texts)
    out.write_text(json.dumps({"control": record, "docs": len(texts)}) + "\n")


def main() -> None:
    data, out = Path(sys.argv[1]), Path(sys.argv[2])
    if "--control" in sys.argv:
        control(data, out)
        return
    from datasets import load_dataset  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    import halo  # noqa: F401, PLC0415  (sets TOKENIZERS_PARALLELISM's default, as in a launch)
    from halo.data.pipeline import text_rows  # noqa: PLC0415
    from halo.data.preprocessed.metadata import PreprocessingConfig  # noqa: PLC0415
    from halo.data.preprocessed.tokenization import tokenize_dataset  # noqa: PLC0415

    records = out.with_suffix(".workers")
    records.mkdir(parents=True, exist_ok=True)
    real = text_rows.encode_text_ids
    parent = os.getpid()

    def probed(tokenizer, texts):
        mine = records / f"{os.getpid()}.json"
        if os.getpid() == parent or mine.exists() or len(texts) < 100:
            return real(tokenizer, texts)
        ids, record = measured(real, tokenizer, texts)
        mine.write_text(json.dumps(record | {"docs": len(texts)}) + "\n")
        return ids

    text_rows.encode_text_ids = probed  # forked workers inherit the patched module
    rows = load_dataset("parquet", data_files=str(data / "sample.parquet"), split="train").select(range(40_000))
    tokenizer = AutoTokenizer.from_pretrained(data / "gemma-tok")
    config = PreprocessingConfig(
        model_name_or_path=str(data / "gemma-tok"), mode="text", max_length=4096, tokenizer_backend="hf", num_proc=4
    )
    tokenized = tokenize_dataset(rows, tokenizer, config)
    workers = [json.loads(p.read_text()) for p in sorted(records.glob("*.json"))]
    result = {
        "parent_pid": parent,
        "parent_TOKENIZERS_PARALLELISM": os.environ.get("TOKENIZERS_PARALLELISM"),
        "rows_out": len(tokenized),
        "workers": workers,
    }
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
