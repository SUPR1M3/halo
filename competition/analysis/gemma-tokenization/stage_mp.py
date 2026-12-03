# ruff: noqa: T201
"""The row's tokenize stage on this machine, stock or with the word split: the tokenizer and sample loads, then
tokenize_dataset's map (per-row process_row, the callable pickled once as _PickledOnceCallable does, remove_columns)
and its is_valid_example filter, both at num_proc workers into a fresh datasets cache. One variant per fresh process;
prints one JSON line. With --profile it cProfiles the main process, to show where it waits on the workers.
Usage: stage_mp.py DATA_DIR VARIANT NUM_PROC [--tokenizer=DIR] [--profile]; DIR under DATA_DIR, default gemma-tok. VARIANT is stock, or a "+"-joined set of: split (the
reverted word split), arrow (the Arrow rejection filter), cpickle (the callable pickled by pickle_map_callable),
pyreplace (the reverted literal normalizer, from its last commit), inherit (map workers inherit the callable by
fork, halo's held_for_forked_workers), balance (contiguous ranges of equal text, 64 per worker), fused (rejected rows dropped inside the balanced map, no filter
pass)."""

import collections
import contextlib
import cProfile
import functools
import hashlib
import importlib.util
import json
import os
import pstats
import resource
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

import datasets
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, load_dataset
from multiprocess.reduction import ForkingPickler
from transformers import AutoTokenizer

REPO = Path(__file__).resolve().parents[3]
MAX_LENGTH = 4096
RANGES_PER_WORKER = 64
# The last commit holding the word split, reverted in 856e2be6.
WORD_SPLIT_COMMIT = "a2b214a0"


# Verbatim from scripts/benchmarks/reference/preparation.py (which imports Halo, so it cannot load on this host).
DIGEST_HEX_CHARS = 16
DIGEST_BLOCK_ROWS = 256


def _integer_lists(table: pa.Table, column: str) -> tuple[np.ndarray, np.ndarray]:
    array = table.column(column).combine_chunks()
    kind = array.type
    if not (pa.types.is_list(kind) or pa.types.is_large_list(kind)) or not pa.types.is_integer(kind.value_type):
        raise ValueError(f"column {column!r} is {kind}, not a list of integers: the digest reads token ids only")
    values = array.flatten()
    if array.null_count or values.null_count:
        raise ValueError(f"column {column!r} holds a null row or value: an output row lost its ids")
    offsets = array.offsets.to_numpy()
    return offsets - offsets[0], values.to_numpy().astype("<i8", copy=False)


def digest_rows(dataset, columns) -> dict:
    total, blocks, tokens = hashlib.sha256(), [], 0
    for table in dataset.with_format("arrow").iter(batch_size=DIGEST_BLOCK_ROWS):
        block = hashlib.sha256()
        lists = [(column, *_integer_lists(table, column)) for column in columns]
        for row in range(table.num_rows):
            for column, offsets, values in lists:
                start, end = offsets[row], offsets[row + 1]
                header, payload = f"{column}|({end - start},)".encode(), values[start:end].tobytes()
                for sha in (total, block):
                    sha.update(header)
                    sha.update(payload)
        blocks.append(block.hexdigest()[:DIGEST_HEX_CHARS])
        tokens += sum(int(offsets[-1]) for column, offsets, _ in lists if column == "input_ids")
    return {
        "content_sha256": total.hexdigest(),
        "batch_digests": {"0": blocks},
        "rows": len(dataset),
        "tokens": tokens,
    }


def _load_halo_module(name: str, relpath: str, ref: str | None = None):
    """A Halo module by path (importing the package pulls in torch, absent on this host), from the working tree or from
    commit ``ref``; ``halo.runtime.ranks`` is stubbed for the ones that log on the main process only."""
    for package in ("halo", "halo.runtime"):
        sys.modules.setdefault(package, types.ModuleType(package))
    ranks = sys.modules.setdefault("halo.runtime.ranks", types.ModuleType("halo.runtime.ranks"))
    ranks.is_local_main_process = lambda: True
    path = REPO / relpath
    if ref is not None:
        path = Path(tempfile.mkdtemp()) / Path(relpath).name
        path.write_text(
            subprocess.run(
                ["git", "-C", REPO, "show", f"{ref}:{relpath}"], capture_output=True, text=True, check=True
            ).stdout
        )
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    # Registered under its name, so dill pickles its functions by reference, as for Halo's importable modules,
    # not by value with the module's globals.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def build_text_row_processor(tokenizer, max_length, text_field="text", append_eos=True, truncate=True, prepare=None):
    """Verbatim from halo/data/pipeline/text_rows.py (rejection row as Halo's), plus ``prepare`` applied to the text."""
    eos_id = tokenizer.eos_token_id

    def process_row(row):
        text = row.get(text_field)
        if not isinstance(text, str) or not text:
            return {"input_ids": [0], "attention_mask": [0]}
        if prepare is not None:
            text = prepare(text)
        ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        add_eos = append_eos and eos_id is not None
        if truncate:
            cap = max_length - 1 if add_eos else max_length
            if len(ids) > cap:
                ids = ids[:cap]
        if add_eos:
            ids = ids + [eos_id]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    return process_row


def is_content_bearing(value):
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        if not value:
            return False
        if all(isinstance(item, dict) and ("role" in item or "content" in item) for item in value):
            return any(is_content_bearing(item.get("content")) for item in value)
        if all(isinstance(item, dict) and item.get("type") == "text" for item in value):
            return any(is_content_bearing(item.get("text")) for item in value)
    return True


def is_valid_example(row, filter_field="input_ids"):
    if not is_content_bearing(row.get(filter_field)):
        return False
    mask = row.get("attention_mask")
    return mask is None or any(mask)


def balanced_ranges(dataset, column: str, parts: int) -> tuple[list[int], list[int]]:
    """``parts`` contiguous row ranges holding equal numbers of characters of ``column``, in order."""
    lengths = pc.fill_null(pc.utf8_length(dataset.data.column(column)), 0).to_numpy(zero_copy_only=False)
    cumulative = np.cumsum(lengths)
    total = int(cumulative[-1]) if len(cumulative) else 0
    cuts = [int(np.searchsorted(cumulative, total * k / parts, side="left")) + 1 for k in range(1, parts)]
    bounds = sorted({0, *[min(cut, len(dataset)) for cut in cuts], len(dataset)})
    return bounds[:-1], bounds[1:]


def map_rows(batch, fn, keep=None):
    """As Halo's _map_rows: ``fn`` per row of a batch, keeping the outputs ``keep`` accepts, every column listed."""
    out = {}
    names = list(batch)
    for i in range(len(batch[names[0]]) if names else 0):
        row = fn({name: batch[name][i] for name in names})
        kept = keep is None or keep(row)
        for key, value in row.items():
            column = out.setdefault(key, [])
            if kept:
                column.append(value)
    return out


def map_ranges(batch, rows, fn, keep=None):
    """As Halo's _map_ranges: map_rows over each range's rows, in order."""
    out = collections.defaultdict(list)
    for start, end in zip(batch["start"], batch["end"], strict=True):
        for key, values in map_rows(rows[start:end], fn, keep).items():
            out[key].extend(values)
    return out


def _load_pickled(payload):
    return ForkingPickler.loads(payload)


class PickledOnce:
    """As halo's _PickledOnceCallable: the callable is pickled once, not per task, by ``dumps``."""

    def __init__(self, fn, dumps=None):
        self._fn = fn
        self._dumps = dumps or (lambda value: bytes(ForkingPickler.dumps(value)))
        self._payload = None
        self.inherited = None  # (loader, key) while a fork-started pool's workers can look the callable up

    def __call__(self, *args, **kwargs):
        return self._fn(*args, **kwargs)

    def __reduce__(self):
        if self.inherited is not None:
            return self.inherited
        if self._payload is None:
            self._payload = self._dumps(self._fn)
        return _load_pickled, (self._payload,)


class Traced:
    """With STAGE_TRACE set, each worker rewrites ``<dir>/<tag>-<pid>`` every 200 calls (and on its first) with its first
    and latest call times, so a timeline shows how long each shard ran against the operation's wall clock."""

    def __init__(self, fn, tag):
        self._fn, self._tag, self._first, self._calls = fn, tag, None, 0

    def __call__(self, *args, **kwargs):
        out = self._fn(*args, **kwargs)
        trace = os.environ.get("STAGE_TRACE")
        if trace:
            now = time.time()
            self._first = self._first or now
            self._calls += 1
            if self._calls == 1 or self._calls % 200 == 0:
                Path(trace, f"{self._tag}-{os.getpid()}").write_text(f"{self._first} {now} {self._calls}")
        return out


def run(data_dir: str, variant: str, num_proc: int, tokenizer: str = "gemma-tok") -> dict:
    cache = tempfile.mkdtemp(dir=data_dir)
    datasets.config.HF_DATASETS_CACHE = Path(cache)
    datasets.disable_progress_bars()
    marks = {}
    walls = {"start": time.time()}
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(f"{data_dir}/{tokenizer}")
    installed = False
    flags = set(variant.split("+")) - {"stock"}
    unknown = flags - {"split", "arrow", "cpickle", "pyreplace", "inherit", "balance", "fused"}
    assert not unknown, unknown
    dumps = None
    if "cpickle" in flags:
        pickler = _load_halo_module("map_callable_pickler", "halo/data/pipeline/map_callable_pickler.py")
        dumps = pickler.pickle_map_callable
    if "split" in flags:
        word_split = _load_halo_module("word_split", "halo/model_loading/word_split.py", WORD_SPLIT_COMMIT)
        installed = word_split.install_word_split(tok)
    marks["tokenizer"] = time.perf_counter()
    ds = load_dataset("parquet", data_files=f"{data_dir}/sample.parquet", cache_dir=cache)["train"]
    marks["sample"] = time.perf_counter()
    walls["map_start"] = time.time()
    prepare = None
    if "pyreplace" in flags:
        # Halo's literal_normalizer_in_python, entered for the rest of this process.
        literal = _load_halo_module("literal_normalizer", "halo/model_loading/literal_normalizer.py", "7cb54d36")
        hoisted = literal.literal_normalizer_in_python(tok)
        prepare = hoisted.__enter__()  # ``hoisted`` stays referenced: collecting it would restore the normalizer
        assert prepare is None or tok.backend_tokenizer.normalizer is None
    fn = PickledOnce(Traced(build_text_row_processor(tok, MAX_LENGTH, truncate=False, prepare=prepare), "map"), dumps)
    held = contextlib.nullcontext()
    if "inherit" in flags:
        # Halo's held_for_forked_workers: the workers look the callable up in the table they inherit at fork.
        transport = _load_halo_module("map_callable_pickler", "halo/data/pipeline/map_callable_pickler.py")
        held = transport.held_for_forked_workers(fn._fn, "stage-map")
    if "balance" in flags:
        # Contiguous ranges of equal text, RANGES_PER_WORKER per worker, instead of datasets' equal-row shards: datasets
        # gives each worker an equal count of ranges, so equal text, and each call returns a few hundred rows.
        starts, ends = balanced_ranges(ds, "text", num_proc * RANGES_PER_WORKER)
        ranges = Dataset.from_dict({"start": starts, "end": ends})
        keep = is_valid_example if "fused" in flags else None
        fn = PickledOnce(functools.partial(map_ranges, rows=ds, fn=fn._fn, keep=keep), dumps)
        if "inherit" in flags:
            held = transport.held_for_forked_workers(fn._fn, "stage-map")
    with held as key:
        if key is not None:
            fn.inherited = (transport.load_inherited_map_callable, (key,))
        if "balance" in flags:
            mapped = ranges.map(
                fn,
                batched=True,
                batch_size=1,
                remove_columns=["start", "end"],
                num_proc=num_proc,
                cache_file_name=f"{cache}/map.arrow",
            )
        else:
            mapped = ds.map(
                fn, remove_columns=ds.column_names, num_proc=num_proc, cache_file_name=f"{cache}/map.arrow"
            )
    marks["map"] = time.perf_counter()
    walls["map_end"] = time.time()
    if "fused" in flags:
        assert "balance" in flags, "fused is measured on top of balance"
        kept = mapped  # the map already dropped the rejected rows
    elif "arrow" in flags:
        # As filter_rejected_rows: the Arrow predicate over unformatted token-id rows, handed back unformatted.
        rejected_rows = _load_halo_module("rejected_rows", "halo/data/pipeline/rejected_rows.py")
        assert rejected_rows.holds_token_id_rows(mapped)
        kept = (
            mapped.with_format("arrow")
            .filter(
                PickledOnce(
                    Traced(functools.partial(rejected_rows.valid_token_rows, filter_field="input_ids"), "filter"),
                    dumps,
                ),
                batched=True,
                num_proc=num_proc,
                cache_file_name=f"{cache}/filter.arrow",
            )
            .with_format(None)
        )
    else:
        kept = mapped.filter(
            PickledOnce(Traced(is_valid_example, "filter"), dumps),
            num_proc=num_proc,
            cache_file_name=f"{cache}/filter.arrow",
        )
    marks["filter"] = time.perf_counter()
    walls["filter_end"] = time.time()
    ids = kept.with_format("arrow")["input_ids"]
    flat = [chunk.flatten() for chunk in ids.chunks]
    tokens = sum(len(values) for values in flat)
    digest = hashlib.sha256()
    for values in flat:
        digest.update(values.to_numpy().tobytes())
    digest = digest.hexdigest()
    kit = digest_rows(kept, ("input_ids",))
    main = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    prev, seconds = t0, {}
    for name, mark in marks.items():
        seconds[name] = round(mark - prev, 3)
        prev = mark
    stage = marks["filter"] - t0
    return {
        "variant": variant,
        "split_installed": installed,
        "num_proc": num_proc,
        "stage_s": round(stage, 3),
        "seconds": seconds,
        "tokens": tokens,
        "tokens_per_s": round(tokens / stage),
        "main_cpu_s": round(main.ru_utime + main.ru_stime, 2),
        "workers_cpu_s": round(children.ru_utime + children.ru_stime, 2),
        "cpu_per_worker_s": round((children.ru_utime + children.ru_stime) / num_proc / stage, 3),
        "ids_sha256": digest[:16],
        "normalizer_in_python": prepare is not None,
        "kit_content_sha256": kit["content_sha256"][:16],
        "kit_batch_digests_sha256": hashlib.sha256(json.dumps(kit["batch_digests"]).encode()).hexdigest()[:16],
        "kit_rows": kit["rows"],
        "walls": walls,
    }


if __name__ == "__main__":
    data_dir, variant, num_proc = sys.argv[1], sys.argv[2], int(sys.argv[3])
    tokenizer_dir = next((arg.split("=", 1)[1] for arg in sys.argv if arg.startswith("--tokenizer=")), "gemma-tok")
    if "--profile" in sys.argv:
        profile = cProfile.Profile()
        result = profile.runcall(run, data_dir, variant, num_proc, tokenizer_dir)
        print(json.dumps(result), flush=True)
        pstats.Stats(profile).sort_stats("cumulative").print_stats(30)
    else:
        print(json.dumps(run(data_dir, variant, num_proc, tokenizer_dir)))
