# ruff: noqa: T201, SIM115
"""A traced copy of the row's tokenize stage (stage_mp.py): when each process works on what. Every process writes its
phase events, (pid, role, op, phase, start_ns, end_ns, extra), with time.monotonic_ns() to TRACE_DIR/events-<pid>.jsonl.
A thread in the main process samples every process's CPU % every 50 ms with psutil into TRACE_DIR/cpu.jsonl.

Main: tokenizer load, sample load, then per operation (map, filter): fingerprint, payload pickle, manager start, pool
start, waiting for results, result collection, concat. Workers (forked): process start, unpickle, each 1000-row batch
(encode, row build, the rest) and its Arrow write, shard start and end.

Instrumentation is by wrapping datasets and multiprocess functions in this process before any pool forks, so forked
workers inherit it. Nothing in Halo is changed. Usage, from the repo root:
  trace_stage.py DATA_DIR VARIANT NUM_PROC TRACE_DIR [--tokenizer=DIR]   (VARIANT as stage_mp.py: stock, arrow+cpickle)
"""

import functools
import gc
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import datasets
import datasets.arrow_dataset as arrow_dataset
import datasets.fingerprint
import multiprocess.connection
import multiprocess.context
import multiprocess.pool
import multiprocess.queues
import psutil
from datasets import load_dataset
from datasets.arrow_writer import ArrowWriter
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gemma-tokenization"))
import stage_mp  # noqa: E402

MAX_LENGTH = stage_mp.MAX_LENGTH
SAMPLE_S = 0.05

trace_dir = ""  # set by __main__
role = "main"
op = "setup"  # the operation the main process is in; forked workers inherit it
_sink = None


def _emit(phase: str, start_ns: int, end_ns: int, **extra) -> None:
    global _sink
    if not trace_dir:
        return
    if _sink is None or _sink[0] != os.getpid():
        _sink = (os.getpid(), open(f"{trace_dir}/events-{os.getpid()}.jsonl", "a", buffering=1))
    record = {"pid": os.getpid(), "role": role, "op": op, "phase": phase, "start": start_ns, "end": end_ns, **extra}
    _sink[1].write(json.dumps(record) + "\n")


class span:
    def __init__(self, phase: str, **extra):
        self.phase, self.extra = phase, extra

    def __enter__(self):
        self.start = time.monotonic_ns()
        return self

    def __exit__(self, *exc):
        _emit(self.phase, self.start, time.monotonic_ns(), **self.extra)


def _wrap(owner, name: str, phase: str) -> None:
    original = getattr(owner, name)

    @functools.wraps(original)
    def traced(*args, **kwargs):
        with span(phase):
            return original(*args, **kwargs)

    setattr(owner, name, traced)


def _after_fork_in_child() -> None:
    global role
    role = "forked"  # a pool worker or the manager; the shard events tell which
    now = time.monotonic_ns()
    _emit("process start", now, now)


# --- worker side: per-batch accounting of the row function and the writer's flushes ---
_batch = {"start": None, "encode": 0, "build": 0, "rows": 0}


def _batch_reset(now: int) -> None:
    _batch.update(start=now, encode=0, build=0, rows=0)


def traced_row_processor(tokenizer, max_length, prepare=None):
    """stage_mp's process_row, timing the encode and the row build of each row into the current batch."""
    eos_id = tokenizer.eos_token_id

    def process_row(row):
        text = row.get("text")
        if not isinstance(text, str) or not text:
            return {"input_ids": [0], "attention_mask": [0]}
        if _batch["start"] is None:
            _batch_reset(time.monotonic_ns())
        a = time.monotonic_ns()
        ids = tokenizer(prepare(text) if prepare else text, add_special_tokens=False, truncation=False)["input_ids"]
        b = time.monotonic_ns()
        row_out = {"input_ids": ids + [eos_id], "attention_mask": [1] * (len(ids) + 1)}
        _batch["encode"] += b - a
        _batch["build"] += time.monotonic_ns() - b
        _batch["rows"] += 1
        return row_out

    return process_row


def _patch_writer() -> None:
    original = ArrowWriter.write_examples_on_file

    def traced(self):
        start = time.monotonic_ns()
        if _batch["start"] is not None and _batch["rows"]:
            _emit(
                "batch",
                _batch["start"],
                start,
                rows=_batch["rows"],
                encode_ns=_batch["encode"],
                build_ns=_batch["build"],
            )
        result = original(self)
        end = time.monotonic_ns()
        _emit("arrow write", start, end)
        _batch_reset(end)
        return result

    ArrowWriter.write_examples_on_file = traced


def _patch_map_single() -> None:
    original = arrow_dataset.Dataset._map_single

    @functools.wraps(original)
    def traced(*args, **kwargs):
        global role
        role = "worker" if os.getpid() != MAIN_PID else role
        start = time.monotonic_ns()
        _batch_reset(start)
        _batch["start"] = None
        try:
            yield from original(*args, **kwargs)
        finally:
            _emit("shard", start, time.monotonic_ns(), rank=kwargs.get("rank"), rows=len(kwargs.get("shard") or []))

    arrow_dataset.Dataset._map_single = staticmethod(traced)


BIG_MESSAGE = 1 << 20


def _patch_task_queue() -> None:
    """multiprocess's SimpleQueue.put/get and Connection.send with timing: the pool's task thread pickles and sends each
    task, a worker waits for, receives and loads it. Only messages of 1 MiB or more (the tasks carrying the payload) are recorded."""
    pickler = multiprocess.queues._ForkingPickler

    def put(self, obj):
        a = time.monotonic_ns()
        data = pickler.dumps(obj)
        b = time.monotonic_ns()
        if self._wlock is None:
            self._writer.send_bytes(data)
        else:
            with self._wlock:
                self._writer.send_bytes(data)
        if len(data) >= BIG_MESSAGE:
            c = time.monotonic_ns()
            _emit("task pickle", a, b, bytes=len(data))
            _emit("task send", b, c, bytes=len(data))

    def get(self):
        a = time.monotonic_ns()
        with self._rlock:
            data = self._reader.recv_bytes()
        b = time.monotonic_ns()
        obj = pickler.loads(data)
        if len(data) >= BIG_MESSAGE:
            _emit("task wait and receive", a, b, bytes=len(data))
            _emit("task load", b, time.monotonic_ns(), bytes=len(data))
        return obj

    multiprocess.queues.SimpleQueue.put = put
    multiprocess.queues.SimpleQueue.get = get

    # The pool's task thread sends through the queue's connection directly (Pool._quick_put).
    connection = multiprocess.connection._ConnectionBase

    def send(self, obj):
        self._check_closed()
        self._check_writable()
        a = time.monotonic_ns()
        data = multiprocess.connection._ForkingPickler.dumps(obj)
        b = time.monotonic_ns()
        self._send_bytes(data)
        if len(data) >= BIG_MESSAGE:
            _emit("task pickle", a, b, bytes=len(data))
            _emit("task send", b, time.monotonic_ns(), bytes=len(data))

    connection.send = send


_gc_started: dict[str, int] = {}


def _on_gc(phase: str, info: dict) -> None:
    """Every garbage collection of 1 ms or more, in every process (forked children inherit the callback)."""
    if phase == "start":
        _gc_started["t"] = time.monotonic_ns()
    elif "t" in _gc_started:
        start = _gc_started.pop("t")
        if time.monotonic_ns() - start >= 1_000_000:
            _emit("gc", start, time.monotonic_ns(), generation=info.get("generation"))


def _patch_main() -> None:
    _wrap(arrow_dataset, "update_fingerprint", "fingerprint")
    _wrap(datasets.fingerprint, "update_fingerprint", "fingerprint (transform)")
    _wrap(multiprocess.context.BaseContext, "Manager", "manager start")
    _wrap(arrow_dataset, "_concatenate_map_style_datasets", "concat")
    original_init = multiprocess.pool.Pool.__init__

    def traced_init(self, *args, **kwargs):
        with span("pool start"):
            original_init(self, *args, **kwargs)

    multiprocess.pool.Pool.__init__ = traced_init
    original_iflatmap = arrow_dataset.iflatmap_unordered

    def traced_iflatmap(*args, **kwargs):
        start, first = time.monotonic_ns(), None
        for item in original_iflatmap(*args, **kwargs):
            if first is None:
                first = time.monotonic_ns()
                _emit("waiting for first result", start, first)
            yield item
        end = time.monotonic_ns()
        _emit("result collection", first or start, end)

    arrow_dataset.iflatmap_unordered = traced_iflatmap


class _TracedPickledOnce(stage_mp.PickledOnce):
    def __reduce__(self):
        if self._payload is None:
            with span("payload pickle"):
                self._payload = self._dumps(self._fn)
        return _load_traced, (self._payload,)


def _load_traced(payload):
    with span("unpickle", bytes=len(payload)):
        return stage_mp.ForkingPickler.loads(payload)


def _sample_cpu(stop: threading.Event) -> None:
    sink = open(f"{trace_dir}/cpu.jsonl", "a", buffering=1)
    system = open(f"{trace_dir}/system.jsonl", "a", buffering=1)
    psutil.cpu_percent(interval=None)
    procs: dict[int, psutil.Process] = {}
    main = psutil.Process()
    while not stop.is_set():
        now = time.monotonic_ns()
        for proc in [main, *main.children(recursive=True)]:
            tracked = procs.setdefault(proc.pid, proc)
            try:
                percent = tracked.cpu_percent(interval=None)
            except psutil.Error:
                continue
            sink.write(json.dumps({"t": now, "pid": proc.pid, "cpu": percent}) + "\n")
        disk = psutil.disk_io_counters()
        memory = psutil.virtual_memory()
        system.write(
            json.dumps(
                {
                    "t": now,
                    "cpu": psutil.cpu_percent(interval=None),
                    "used_mb": memory.used >> 20,
                    "cached_mb": getattr(memory, "cached", 0) >> 20,
                    "dirty_mb": _dirty_mb(),
                    "write_mb": (disk.write_bytes >> 20) if disk else None,
                    "ctx_switches": psutil.cpu_stats().ctx_switches,
                }
            )
            + "\n"
        )
        stop.wait(SAMPLE_S)


def _dirty_mb():
    """Linux page cache waiting to be written back (Dirty in /proc/meminfo), in MiB; None elsewhere."""
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("Dirty:"):
                return int(line.split()[1]) >> 10
    except OSError:
        return None
    return None


MAIN_PID = os.getpid()


def run(data_dir: str, variant: str, num_proc: int, tokenizer_dir: str) -> dict:
    global op
    flags = set(variant.split("+")) - {"stock"}
    assert not flags - {"arrow", "cpickle"}, flags
    cache = tempfile.mkdtemp(dir=data_dir)
    datasets.config.HF_DATASETS_CACHE = Path(cache)
    datasets.disable_progress_bars()
    _patch_main()
    _patch_writer()
    _patch_map_single()
    _patch_task_queue()
    gc.callbacks.append(_on_gc)
    os.register_at_fork(after_in_child=_after_fork_in_child)
    stop = threading.Event()
    sampler = threading.Thread(target=_sample_cpu, args=(stop,), daemon=True)
    sampler.start()
    clock = time.monotonic_ns()
    with span("tokenizer load"):
        tok = AutoTokenizer.from_pretrained(f"{data_dir}/{tokenizer_dir}")
    dumps = None
    if "cpickle" in flags:
        dumps = stage_mp._load_halo_module(
            "map_callable_pickler", "halo/data/pipeline/map_callable_pickler.py"
        ).pickle_map_callable
    with span("sample load"):
        ds = load_dataset("parquet", data_files=f"{data_dir}/sample.parquet", cache_dir=cache)["train"]
    op = "map"
    fn = _TracedPickledOnce(traced_row_processor(tok, MAX_LENGTH), dumps)
    with span("operation"):
        mapped = ds.map(fn, remove_columns=ds.column_names, num_proc=num_proc, cache_file_name=f"{cache}/map.arrow")
    op = "filter"
    with span("operation"):
        if "arrow" in flags:
            rejected_rows = stage_mp._load_halo_module("rejected_rows", "halo/data/pipeline/rejected_rows.py")
            predicate = _TracedPickledOnce(
                functools.partial(rejected_rows.valid_token_rows, filter_field="input_ids"), dumps
            )
            kept = (
                mapped.with_format("arrow")
                .filter(predicate, batched=True, num_proc=num_proc, cache_file_name=f"{cache}/filter.arrow")
                .with_format(None)
            )
        else:
            kept = mapped.filter(
                _TracedPickledOnce(stage_mp.is_valid_example, dumps),
                num_proc=num_proc,
                cache_file_name=f"{cache}/filter.arrow",
            )
    end = time.monotonic_ns()
    op = "done"
    stop.set()
    sampler.join()
    kit = stage_mp.digest_rows(kept, ("input_ids",))
    summary = {
        "variant": variant,
        "tokenizer": tokenizer_dir,
        "num_proc": num_proc,
        "clock_ns": [clock, end],
        "stage_s": round((end - clock) / 1e9, 3),
        "rows": kit["rows"],
        "tokens": kit["tokens"],
        "kit_content_sha256": kit["content_sha256"][:16],
        "platform": sys.platform,
        "start_method": multiprocess.get_start_method(),
    }
    Path(trace_dir, "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    data_dir, variant, num_proc, trace_dir = sys.argv[1], sys.argv[2], int(sys.argv[3]), os.path.abspath(sys.argv[4])
    os.makedirs(trace_dir, exist_ok=True)
    tok_dir = next((arg.split("=", 1)[1] for arg in sys.argv if arg.startswith("--tokenizer=")), "gemma-tok")
    print(json.dumps(run(data_dir, variant, num_proc, tok_dir)))
