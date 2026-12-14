# ruff: noqa: T201
"""The serial part of the gemma tokenization clock, one part per fresh process, single process, no workers.
Usage: serial_profile.py MODE ARGS... [--profile]
  tok TOKDIR            load_tokenizer (verbatim body), split into from_pretrained, overrides, the three log lines
  rust TOKDIR           tokenizers.Tokenizer.from_file(tokenizer.json) alone (the Rust parse)
  data PARQUET          load_input_dataset's local branch (verbatim), cache bytes, CPU and threads
  pqread PARQUET        pyarrow reads and decompresses the file, as datasets' builder does, and with read_table
  key TOKDIR PARQUET    Halo's real map_cache_key on this map: _tokenizer_content_sig, the plain map's name,
                        _text_balanced_ranges and the ranges map's name, as coordinated_map computes them at 16 workers
Prints one JSON line; with --profile, the cProfile top 15 by cumulative time follows on stderr.
HF_DATASETS_CACHE must name a fresh directory, set before this process starts."""

import cProfile
import hashlib
import importlib.util
import io
import json
import logging
import os
import pstats
import resource
import sys
import threading
import time
import types
from pathlib import Path

HALO = Path(os.environ["HALO_TREE"])
PROFILE = "--profile" in sys.argv
ARGS = [a for a in sys.argv[1:] if a != "--profile"]

# Before the clock, as the kit: the libraries imported (Halo's own import does it), CLI logging configured.
import datasets  # noqa: E402, F401 (imported before the clock, as the kit's Halo import does)
import psutil  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.dataset as pads  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import tokenizers  # noqa: E402
from datasets import Dataset, DatasetDict, load_dataset  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO, force=True)
logger = logging.getLogger("halo.data.preprocessed.prepare_dataset_tool")


def warm(path: Path) -> None:
    """The kit reads the tokenizer files and the sample before its clock (file_sha256): page cache warm."""
    for f in [path] if path.is_file() else sorted(path.iterdir()):
        if f.is_file():
            with f.open("rb") as h:
                while h.read(1 << 24):
                    pass


def rusage() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def run(fn):
    """(result, seconds, cpu seconds, top-15 text or None)."""
    cpu0, t0 = rusage(), time.perf_counter()
    if PROFILE:
        prof = cProfile.Profile()
        out = prof.runcall(fn)
    else:
        out = fn()
    dt, dcpu = time.perf_counter() - t0, rusage() - cpu0
    text = None
    if PROFILE:
        buf = io.StringIO()
        pstats.Stats(prof, stream=buf).strip_dirs().sort_stats("cumulative").print_stats(15)
        text = buf.getvalue()
        global PROF
        PROF = prof
    return out, dt, dcpu, text


PROF = None


def profiled_cum(names: list[str]) -> dict:
    """Cumulative seconds of functions matching each name, from the last profile (max over matches)."""
    if PROF is None:
        return {}
    stats = pstats.Stats(PROF).stats
    found = {}
    for name in names:
        best = 0.0
        for (file, _line, func), (_cc, _nc, _tt, ct, _callers) in stats.items():
            if func == name or f"{Path(file).name}:{func}" == name:
                best = max(best, ct)
        found[name] = round(best, 4)
    return found


class ThreadSampler:
    """Peak thread count and per-thread CPU of this process, sampled every 5 ms."""

    def __init__(self):
        self.proc, self.peak, self.stop = psutil.Process(), 0, threading.Event()

    def __enter__(self):
        self.before = self._threads()
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()
        return self

    def _threads(self):
        """{thread id: CPU s}; macOS's per-thread call fails when a thread exits mid-read, so it is retried."""
        for _ in range(20):
            try:
                return {t.id: t.user_time + t.system_time for t in self.proc.threads()}
            except RuntimeError:
                time.sleep(0.001)
        return {}

    def _loop(self):
        self.last = dict(self.before)
        while not self.stop.is_set():
            self.peak = max(self.peak, self.proc.num_threads())
            for tid, cpu in self._threads().items():
                self.last[tid] = max(cpu, self.last.get(tid, 0.0))
            time.sleep(0.005)

    def __exit__(self, *exc):
        self.stop.set()
        self.t.join()
        for tid, cpu in self._threads().items():
            self.last[tid] = max(cpu, self.last.get(tid, 0.0))
        busy = {tid: round(cpu - self.before.get(tid, 0.0), 3) for tid, cpu in self.last.items()}
        self.busy = sorted((v for v in busy.values() if v >= 0.01), reverse=True)


# ---- part 1: load_tokenizer, the body of halo/data/preprocessed/prepare_dataset_tool.py:84 with the config's values
# (pad/eos/bos/chat_template None, trust_remote_code False), split by timers.
def mode_tok(tokdir: str) -> dict:
    warm(Path(tokdir))
    split = {}

    def load_tokenizer():
        t = time.perf_counter()
        logger.info(f"Loading tokenizer from {tokdir}")
        split["log_loading"] = time.perf_counter() - t
        t = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(tokdir, trust_remote_code=False)
        split["from_pretrained"] = time.perf_counter() - t
        t = time.perf_counter()
        # apply_tokenizer_overrides with every override None: only the pad fallback runs.
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        split["apply_tokenizer_overrides"] = time.perf_counter() - t
        t = time.perf_counter()
        logger.info(f"Tokenizer vocab size: {len(tokenizer)}")
        split["log_vocab_size"] = time.perf_counter() - t
        t = time.perf_counter()
        logger.info(f"Pad token: {tokenizer.pad_token}")
        split["log_pad"] = time.perf_counter() - t
        t = time.perf_counter()
        logger.info(f"EOS token: {tokenizer.eos_token}")
        split["log_eos"] = time.perf_counter() - t
        return tokenizer

    tokenizer, dt, dcpu, top = run(load_tokenizer)
    # After the clock: len() alone and the backend's count, three times each.
    lens, sizes = [], []
    for _ in range(3):
        t = time.perf_counter()
        n = len(tokenizer)
        lens.append(time.perf_counter() - t)
        t = time.perf_counter()
        m = tokenizer.backend_tokenizer.get_vocab_size(with_added_tokens=True)
        sizes.append(time.perf_counter() - t)
    result = {
        "mode": "tok",
        "tokdir": Path(tokdir).name,
        "total_s": round(dt, 4),
        "cpu_s": round(dcpu, 4),
        "split_s": {k: round(v, 4) for k, v in split.items()},
        "len": n,
        "len_s": [round(x, 5) for x in lens],
        "backend_vocab_size": m,
        "backend_vocab_size_s": [round(x, 6) for x in sizes],
        "same": n == m,
        "class": type(tokenizer).__name__,
        "kit_tokenizer_sha256": hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest()[:16],
        "pad": tokenizer.pad_token,
        "eos": tokenizer.eos_token,
    }
    if PROFILE:
        result["profiled_cum_s"] = profiled_cum(
            [
                "from_pretrained",
                "_find_and_load",
                "from_file",
                "get_tokenizer_config",
                "tokenizer_class_from_name",
                "cached_file",
                "_from_pretrained",
                "__init__",
                "__len__",
                "get_vocab",
                "get_added_vocab",
                "add_tokens",
                "_add_tokens",
                "convert_tokens_to_ids",
                "_load_with_tokenizer_json",
            ]
        )
        print(top, file=sys.stderr)
    return result


def mode_rust(tokdir: str) -> dict:
    path = Path(tokdir) / "tokenizer.json"
    warm(path)
    _, dt, dcpu, top = run(lambda: tokenizers.Tokenizer.from_file(str(path)))
    if top:
        print(top, file=sys.stderr)
    return {
        "mode": "rust",
        "tokdir": Path(tokdir).name,
        "from_file_s": round(dt, 4),
        "cpu_s": round(dcpu, 4),
    }


# ---- part 2: load_input_dataset, prepare_dataset_tool.py:119, through load_dataset_from_source's local branch
# (halo/data/sources/loading.py:61): load_dataset("parquet", data_files=key, keep_in_memory=False), then the logs.
def cache_bytes(root: Path) -> dict:
    files = {}
    for p in root.rglob("*"):
        if p.is_file():
            files[str(p.relative_to(root))] = p.stat().st_size
    return files


def mode_data(parquet: str) -> dict:
    cache = Path(os.environ["HF_DATASETS_CACHE"])
    warm(Path(parquet))
    before = cache_bytes(cache)

    def load_input_dataset():
        logger.info(f"Loading dataset from {parquet}")
        logger.info(f"Loading dataset from local file: {parquet}")
        dataset = load_dataset("parquet", data_files=parquet, keep_in_memory=False)
        if isinstance(dataset, Dataset):
            dataset = DatasetDict({"train": dataset})
        for split, ds in dataset.items():
            logger.info(f"  {split}: {len(ds)} examples")
            if ds.column_names:
                logger.info(f"    columns: {ds.column_names}")
        return dataset

    if PROFILE:  # the sampler thread distorts a profiled run
        threads = types.SimpleNamespace(peak=None, busy=[])
        dataset, dt, dcpu, top = run(load_input_dataset)
    else:
        with ThreadSampler() as threads:
            dataset, dt, dcpu, top = run(load_input_dataset)
    after = cache_bytes(cache)
    written = {k: v for k, v in after.items() if k not in before}
    arrow = {k: v for k, v in written.items() if k.endswith(".arrow")}
    result = {
        "mode": "data",
        "total_s": round(dt, 4),
        "cpu_s": round(dcpu, 4),
        "cpu_per_wall": round(dcpu / dt, 3),
        "peak_threads": threads.peak,
        "threads_with_cpu_s": threads.busy[:8],
        "cache_bytes_written": sum(written.values()),
        "arrow_files": arrow,
        "rows": len(dataset["train"]),
        "cache_files": [Path(c["filename"]).name for c in dataset["train"].cache_files],
    }
    if PROFILE:
        result["profiled_cum_s"] = profiled_cum(
            [
                "load_dataset",
                "load_dataset_builder",
                "download_and_prepare",
                "_download_and_prepare",
                "_prepare_split",
                "_prepare_split_single",
                "_generate_tables",
                "to_batches",
                "write_table",
                "finalize",
                "as_dataset",
                "_find_and_load",
                "resolve_pattern",
                "_cast_table",
                "from_batches",
                "_build_single_dataset",
                "_create_builder_config",
                "get_module",
                "_info",
                "_split_generators",
                "close",
                "write",
                "_write_table",
            ]
        )
        print(top, file=sys.stderr)
    return result


def mode_pqread(parquet: str) -> dict:
    """The Parquet read and decompress alone: as datasets' builder (one fragment, no readahead, one batch) and
    pq.read_table with and without threads; then writing the table as datasets' Arrow stream would, to /dev/null-like
    memory and to a file in the fresh cache, to time the copy."""
    warm(Path(parquet))
    out = {"mode": "pqread"}
    with ThreadSampler() as threads:
        cpu0, t0 = rusage(), time.perf_counter()
        with open(parquet, "rb") as f:
            frag = pads.ParquetFileFormat().make_fragment(f)
            batches = list(
                frag.to_batches(
                    batch_size=frag.row_groups[0].num_rows,
                    batch_readahead=0,
                    fragment_readahead=0,
                )
            )
        table = pa.Table.from_batches(batches)
        out["builder_read_s"] = round(time.perf_counter() - t0, 4)
        out["builder_read_cpu_s"] = round(rusage() - cpu0, 4)
    out["builder_read_peak_threads"] = threads.peak
    out["builder_read_threads_with_cpu_s"] = threads.busy[:8]
    for use_threads in (True, False):
        cpu0, t0 = rusage(), time.perf_counter()
        pq.read_table(parquet, use_threads=use_threads)
        out[f"read_table_threads_{use_threads}_s"] = round(time.perf_counter() - t0, 4)
        out[f"read_table_threads_{use_threads}_cpu_s"] = round(rusage() - cpu0, 4)
    cache = Path(os.environ["HF_DATASETS_CACHE"])
    target = cache / "copy.arrow"
    cpu0, t0 = rusage(), time.perf_counter()
    with (
        pa.OSFile(str(target), "wb") as sink,
        pa.ipc.new_stream(sink, table.schema) as writer,
    ):
        writer.write_table(table)
    out["arrow_stream_write_s"] = round(time.perf_counter() - t0, 4)
    out["arrow_stream_write_cpu_s"] = round(rusage() - cpu0, 4)
    out["arrow_stream_bytes"] = target.stat().st_size
    target.unlink()
    out["table_nbytes"] = table.nbytes
    return out


# ---- part 3: Halo's own map_cache_key and coordinated_map, loaded by path; only modules that import torch are stubbed.
class HaloFinder:
    """Loads halo.* from HALO_TREE without running package __init__ files (halo/__init__ reaches torch)."""

    STUBS = {}

    @classmethod
    def find_spec(cls, name, path=None, target=None):
        if name != "halo" and not name.startswith("halo."):
            return None
        if name in cls.STUBS:
            return importlib.util.spec_from_loader(name, cls.StubLoader(cls.STUBS[name]))
        rel = HALO / name.replace(".", "/")
        if rel.is_dir():
            spec = importlib.util.spec_from_loader(name, cls.StubLoader({}), is_package=True)
            spec.submodule_search_locations = [str(rel)]
            return spec
        if rel.with_suffix(".py").is_file():
            return importlib.util.spec_from_file_location(name, rel.with_suffix(".py"))
        return None

    class StubLoader:
        def __init__(self, attrs):
            self.attrs = attrs

        def create_module(self, spec):
            return None

        def exec_module(self, module):
            module.__dict__.update(self.attrs)


HaloFinder.STUBS = {
    "halo.hardware": {"available_cpu_count": lambda: os.cpu_count() or 1},
    "halo.runtime.ranks": {
        "is_local_main_process": lambda: True,
        "is_global_main_process": lambda: True,
        "get_node_rank": lambda: 0,
        "get_global_rank": lambda: 0,
        "get_local_world_size": lambda: 1,
    },
    # Collectives coordinated_map imports; the timed functions (_text_balanced_ranges, _map_ranges) call none.
    "halo.runtime.collectives": {"broadcast_from_rank0": None},
    "halo.runtime.consensus": {"store_join_recorded_failure": None},
    "halo.runtime.filesystem": {"fs_aware_makedirs": None, "is_fs_load_rank": None},
}


def mode_key(tokdir: str, parquet: str) -> dict:
    sys.meta_path.insert(0, HaloFinder)
    from halo.data.pipeline import coordinated_map as cm  # noqa: PLC0415
    from halo.data.pipeline import map_cache_key as mck  # noqa: PLC0415
    from halo.data.pipeline.text_rows import build_text_batch_processor  # noqa: PLC0415

    warm(Path(tokdir))
    warm(Path(parquet))
    tokenizer = AutoTokenizer.from_pretrained(tokdir, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dataset = load_dataset("parquet", data_files=parquet, keep_in_memory=False)["train"]
    # tokenize_dataset's text-mode map, as _row_processor builds it from the row's config.
    map_fn = build_text_batch_processor(
        tokenizer=tokenizer,
        max_length=4096,
        text_field="text",
        append_eos=True,
        truncate=False,
    )
    map_kwargs = {"remove_columns": list(dataset.column_names), "batched": True}
    desc = "tokenizing train"
    out = {"mode": "key", "tokdir": Path(tokdir).name}
    which = ARGS[3] if len(ARGS) > 3 else "all"

    if which in ("all", "sig"):
        sig, dt, dcpu, top = run(lambda: mck._tokenizer_content_sig(tokenizer))
        out["content_sig_s"], out["content_sig"] = round(dt, 4), sig
        if top:
            out["content_sig_cum_s"] = profiled_cum(
                [
                    "to_str",
                    "loads",
                    "dumps",
                    "encode",
                    "md5",
                    "_iterencode",
                    "iterencode",
                    "decode",
                    "raw_decode",
                ]
            )
            print(top, file=sys.stderr)
            return out
    if which in ("all", "name"):
        # A fresh object: nothing above is cached on the tokenizer, but say so in the numbers by timing the call as
        # coordinated_map makes it (map_cache_file_name for the plain map, coordinated_map.py:329).
        source, dt, dcpu, top = run(lambda: mck.map_cache_file_name("map", map_fn, dataset, desc, map_kwargs))
        out["source_name_s"], out["source_name"] = round(dt, 4), source
        if top:
            out["source_name_cum_s"] = profiled_cum(
                [
                    "_tokenizer_content_sig",
                    "function_cache_id",
                    "getsource",
                    "_closure_fingerprint",
                    "kwargs_fingerprint",
                    "dataset_identity_key",
                    "_leaf_tokenizer_identity",
                    "__len__",
                    "_template_sig",
                ]
            )
            print(top, file=sys.stderr)
            return out
        ranges, dt, _, _ = run(lambda: cm._text_balanced_ranges(dataset, "text", 16 * cm._RANGES_PER_WORKER))
        out["balanced_ranges_s"], out["ranges"] = round(dt, 4), len(ranges)
        import functools  # noqa: PLC0415

        fn = functools.partial(cm._map_ranges, rows=dataset, fn=map_fn, batched=True)
        name, dt, _, _ = run(
            lambda: mck.map_cache_file_name(
                "map",
                fn,
                ranges,
                desc,
                {"batched": True, "batch_size": 1, "remove_columns": ["start", "end"]},
                cache_key_extras={"balanced_map": source},
            )
        )
        out["ranges_name_s"], out["ranges_name"] = round(dt, 4), name
    return out


def mode_overlap(tokdir: str, parquet: str) -> dict:
    """Idea D feasibility: load_input_dataset then _tokenizer_content_sig (serial), or the sig in one background thread
    started before the load and joined after it (bg). Also to_str() stability: 10 calls on the unchanged tokenizer."""
    sys.meta_path.insert(0, HaloFinder)
    from halo.data.pipeline import map_cache_key as mck  # noqa: PLC0415

    how = ARGS[3]
    warm(Path(tokdir))
    warm(Path(parquet))
    tokenizer = AutoTokenizer.from_pretrained(tokdir, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def load_input_dataset():
        dataset = load_dataset("parquet", data_files=parquet, keep_in_memory=False)
        if isinstance(dataset, Dataset):
            dataset = DatasetDict({"train": dataset})
        return dataset

    out = {"mode": "overlap", "how": how, "tokdir": Path(tokdir).name}
    if how == "tostr":
        backend = tokenizer.backend_tokenizer
        texts, times = [], []
        for _ in range(10):
            t0 = time.perf_counter()
            texts.append(backend.to_str())
            times.append(round(time.perf_counter() - t0, 4))
        out["to_str_s"] = times
        out["to_str_identical"] = len(set(texts)) == 1
        out["to_str_len"] = len(texts[0])
        out["to_str_md5"] = hashlib.md5(texts[0].encode()).hexdigest()
        return out
    box = {}
    cpu0, t0 = rusage(), time.perf_counter()
    if how == "serial":
        dataset = load_input_dataset()
        t_load = time.perf_counter() - t0
        sig = mck._tokenizer_content_sig(tokenizer)
    else:

        def work():
            s0 = time.perf_counter()
            box["sig"] = mck._tokenizer_content_sig(tokenizer)
            box["thread_s"] = time.perf_counter() - s0

        thread = threading.Thread(target=work)
        thread.start()
        dataset = load_input_dataset()
        t_load = time.perf_counter() - t0
        thread.join()
        sig = box["sig"]
        out["thread_s"] = round(box["thread_s"], 4)
    out["total_s"] = round(time.perf_counter() - t0, 4)
    out["cpu_s"] = round(rusage() - cpu0, 4)
    out["load_s"] = round(t_load, 4)
    out["sig"] = sig
    out["rows"] = len(dataset["train"])
    return out


def mode_forksig(tokdir: str, parquet: str) -> dict:
    """Idea F stage 1: load_input_dataset then the content sig at use, serial, or with the sig computed in one forked
    helper started before the load (the helper sends the sig and the md5 of the to_str() it hashed; the parent checks
    that md5 against a fresh to_str() at use time and always joins the helper)."""
    sys.meta_path.insert(0, HaloFinder)
    from halo.data.pipeline import map_cache_key as mck  # noqa: PLC0415

    how = ARGS[3]
    warm(Path(tokdir))
    warm(Path(parquet))
    tokenizer = AutoTokenizer.from_pretrained(tokdir, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    backend = tokenizer.backend_tokenizer
    out = {
        "mode": "forksig",
        "how": how,
        "tokdir": Path(tokdir).name,
        "threads_at_fork": threading.active_count(),
        "os_threads_at_fork": psutil.Process().num_threads(),
    }

    def load_input_dataset():
        return load_dataset("parquet", data_files=parquet, keep_in_memory=False)

    t0 = time.perf_counter()
    if how == "serial":
        dataset = load_input_dataset()
        out["load_s"] = round(time.perf_counter() - t0, 4)
        sig = mck._tokenizer_content_sig(tokenizer)
    else:
        read_end, write_end = os.pipe()
        pid = os.fork()
        if pid == 0:  # the helper: hash, write, exit without running the parent's cleanup
            try:
                os.close(read_end)
                raw = backend.to_str()
                message = json.dumps(
                    {
                        "sig": mck._tokenizer_content_sig(tokenizer),
                        "raw_md5": hashlib.md5(raw.encode()).hexdigest(),
                    }
                ).encode()
                os.write(write_end, message)
            finally:
                os._exit(0)
        os.close(write_end)
        out["fork_s"] = round(time.perf_counter() - t0, 4)
        dataset = load_input_dataset()
        out["load_s"] = round(time.perf_counter() - t0, 4)
        t1 = time.perf_counter()
        chunks = []
        while chunk := os.read(read_end, 1 << 16):
            chunks.append(chunk)
        os.close(read_end)
        _, status = os.waitpid(pid, 0)
        out["wait_s"] = round(time.perf_counter() - t1, 4)
        t2 = time.perf_counter()
        fresh = hashlib.md5(backend.to_str().encode()).hexdigest()
        out["guard_s"] = round(time.perf_counter() - t2, 4)
        message = json.loads(b"".join(chunks)) if chunks else {}
        out["helper_status"] = status
        if message.get("raw_md5") == fresh:
            sig = message["sig"]
            out["used_helper"] = True
        else:
            sig = mck._tokenizer_content_sig(tokenizer)
            out["used_helper"] = False
    out["total_s"] = round(time.perf_counter() - t0, 4)
    out["sig"] = sig
    out["sig_inline_now"] = mck._tokenizer_content_sig(tokenizer)
    out["rows"] = len(dataset["train"])
    return out


if __name__ == "__main__":
    mode, rest = ARGS[0], ARGS[1:]
    result = {
        "tok": mode_tok,
        "rust": mode_rust,
        "data": mode_data,
        "pqread": mode_pqread,
        "key": mode_key,
        "overlap": mode_overlap,
        "forksig": mode_forksig,
    }[mode](*rest[:2])
    result["pid"] = os.getpid()
    print(json.dumps(result), flush=True)
