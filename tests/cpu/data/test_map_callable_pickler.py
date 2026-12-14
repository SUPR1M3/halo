#!/usr/bin/env python
"""How a map's callable reaches its workers. Under fork they look it up by a content-derived key in a table they
inherit: the table holds it only while its map runs, a different tokenizer never shares a fingerprint or cache name,
and the ids match one process. Under any other start method the pickle travels, with its captures C-pickled where the
C pickler takes them whole: a worker rebuilds the same callable, a capture reached twice stays one object, a capture
the C pickler refuses still travels by dill, and a captured tokenizer gives the same bytes in every launch."""

import functools
import json
import os
import pickle
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from datasets import Dataset
from multiprocess.reduction import ForkingPickler
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline import map_callable_pickler
from halo.data.pipeline.coordinated_map import coordinated_map
from halo.data.pipeline.map_cache_key import CACHE_KEY_ATTR
from halo.data.pipeline.map_callable_pickler import (
    held_for_forked_workers,
    load_inherited_map_callable,
    pickle_map_callable,
)
from halo.data.pipeline.text_rows import build_text_batch_processor
from tests.common.models import GEMMA4_26B_A4B
from tests.common.tokenizers import load_cached_tokenizer

_REPO = Path(__file__).resolve().parents[3]


class _Scale:
    def __init__(self, factor: int):
        self.factor = factor


class _HoldsLambda:
    def __init__(self):
        self.step = lambda x: x + 1


def _closure(state: _Scale, shared: list):
    def apply(x, offset=0):
        return state.factor * x + len(shared) + offset

    return apply


def _with_state(x, state):
    return state.factor * x


def test_a_closure_comes_back_computing_the_same():
    fn = _closure(_Scale(3), [1, 2])
    assert ForkingPickler.loads(pickle_map_callable(fn))(5) == fn(5) == 17


def test_a_capture_the_c_pickler_takes_is_pickled_there(monkeypatch):
    taken = []
    c_dumps = pickle.dumps

    def recording_dumps(obj, *args, **kwargs):
        taken.append(type(obj))
        return c_dumps(obj, *args, **kwargs)

    monkeypatch.setattr(map_callable_pickler.pickle, "dumps", recording_dumps)
    pickle_map_callable(_closure(_Scale(3), [1]))
    assert taken == [_Scale]


def test_a_capture_reached_twice_comes_back_as_one_object():
    state = _Scale(2)
    rebuilt_fn, rebuilt_state = ForkingPickler.loads(pickle_map_callable((_closure(state, []), state)))
    cells = dict(zip(rebuilt_fn.__code__.co_freevars, rebuilt_fn.__closure__, strict=True))
    assert cells["state"].cell_contents is rebuilt_state
    assert rebuilt_fn(5) == 10


def test_a_capture_the_c_pickler_refuses_travels_by_dill():
    holder = _HoldsLambda()
    fn = functools.partial(_with_state, state=_Scale(4))
    rebuilt_holder, rebuilt_fn = ForkingPickler.loads(pickle_map_callable((holder, fn)))
    assert rebuilt_holder.step(1) == 2
    assert rebuilt_fn(3) == 12


def test_a_capture_naming_a_main_script_function_travels_by_dill(monkeypatch):
    """The C pickler would name ``__main__.<fn>``, which a spawned worker may not hold; dill copies the function."""
    namespace = {"__name__": "__main__"}
    exec("def main_step(x):\n    return x * 7\n", namespace)
    main = sys.modules["__main__"]
    monkeypatch.setattr(main, "main_step", namespace["main_step"], raising=False)
    payload = pickle_map_callable(_Scale(namespace["main_step"]))
    monkeypatch.delattr(main, "main_step")  # the worker's own main script
    assert ForkingPickler.loads(payload).factor(3) == 21


def _word_tokenizer(words: list[str]) -> PreTrainedTokenizerFast:
    backend = Tokenizer(models.WordLevel({word: i for i, word in enumerate(["<unk>", *words])}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", eos_token="<unk>")


_TEXTS = Dataset.from_dict({"text": ["a b c", "c b a a", "b"] * 4})


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    """A fresh coordinated-op cache: a stale hit would skip the map under test."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


def test_a_held_callable_is_in_the_table_only_inside_its_block(monkeypatch):
    monkeypatch.setattr(map_callable_pickler.multiprocess, "get_start_method", lambda: "fork")
    with (
        held_for_forked_workers(len, "cache-x.arrow") as first,
        held_for_forked_workers(abs, "cache-x.arrow") as second,
    ):
        assert (first, second) == ("cache-x.arrow#0", "cache-x.arrow#1")
        assert load_inherited_map_callable(first) is len and load_inherited_map_callable(second) is abs
    with pytest.raises(ValueError, match="boom"), held_for_forked_workers(len, "cache-y.arrow"):
        raise ValueError("boom")
    assert map_callable_pickler._held_for_forked_workers == {}
    with pytest.raises(RuntimeError, match="holds no map callable 'cache-x.arrow#0'"):
        load_inherited_map_callable("cache-x.arrow#0")


@pytest.mark.parametrize("start_method", ["spawn", "forkserver"])
def test_a_pool_not_started_by_fork_gets_no_key(monkeypatch, start_method):
    monkeypatch.setattr(map_callable_pickler.multiprocess, "get_start_method", lambda: start_method)
    with held_for_forked_workers(len, "cache-z.arrow") as key:
        assert key is None
        assert map_callable_pickler._held_for_forked_workers == {}


def _map_ids(tokenizer, num_proc):
    mapped = coordinated_map(
        _TEXTS,
        build_text_batch_processor(tokenizer, 64),
        desc="words",
        num_proc=num_proc,
        remove_columns=["text"],
        batched=True,
    )
    return mapped["input_ids"][:], mapped._fingerprint, getattr(mapped, CACHE_KEY_ATTR)


def test_a_different_tokenizer_never_shares_the_fingerprint():
    """The forked map's fingerprint and cache name come from the tokenizer's content, so a tokenizer with other ids
    can never reuse a cached result, and equal content can."""
    first = _word_tokenizer(["a", "b", "c"])
    other = _word_tokenizer(["c", "b", "a"])
    same = _word_tokenizer(["a", "b", "c"])
    ids, fingerprint, name = _map_ids(first, num_proc=2)
    other_ids, other_fingerprint, other_name = _map_ids(other, num_proc=2)
    same_ids, same_fingerprint, same_name = _map_ids(same, num_proc=2)
    assert ids != other_ids
    assert fingerprint != other_fingerprint and name != other_name
    assert (same_ids, same_fingerprint, same_name) == (ids, fingerprint, name)


def test_forked_workers_encode_alike_after_the_parent_used_rust_parallelism():
    """tokenizers turns its thread pool off in a child forked after the parent used it; the per-row encode uses none."""
    tokenizer = _word_tokenizer(["a", "b", "c"])
    tokenizer(["a b"] * 256)  # a batch: the Rust thread pool runs in the parent before the pool forks
    assert _map_ids(tokenizer, num_proc=2)[0] == _map_ids(tokenizer, num_proc=1)[0]


_SPAWNED = textwrap.dedent(
    """
    import json, multiprocess
    multiprocess.set_start_method("spawn", force=True)
    from datasets import Dataset
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    from halo.data.pipeline.coordinated_map import coordinated_map
    from halo.data.pipeline.text_rows import build_text_batch_processor

    if __name__ == "__main__":
        backend = Tokenizer(models.WordLevel({"<unk>": 0, "a": 1, "b": 2, "c": 3}, unk_token="<unk>"))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", eos_token="<unk>")
        rows = Dataset.from_dict({"text": ["a b c", "c b a a", "b"] * 4})
        mapped = coordinated_map(rows, build_text_batch_processor(tokenizer, 64), desc="spawned", num_proc=2,
                                 remove_columns=["text"], batched=True)
        print(json.dumps({"method": multiprocess.get_start_method(), "ids": mapped["input_ids"][:]}))
    """
)


def test_a_spawn_started_pool_gets_the_pickle(tmp_path):
    """Under spawn the workers share no memory with the parent, so the callable's pickle travels, as before."""
    script = tmp_path / "spawned.py"
    script.write_text(_SPAWNED)
    env = {**os.environ, "HF_DATASETS_CACHE": str(tmp_path / "cache"), "PYTHONPATH": str(_REPO)}
    result = subprocess.run([sys.executable, str(script)], cwd=_REPO, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]
    spawned = json.loads(result.stdout.strip().splitlines()[-1])
    assert spawned["method"] == "spawn"
    assert spawned["ids"] == _map_ids(_word_tokenizer(["a", "b", "c"]), num_proc=1)[0]


_LAUNCH = textwrap.dedent(
    """
    import hashlib, json, sys
    from datasets import Dataset
    from multiprocess.reduction import ForkingPickler
    from halo.data.pipeline.coordinated_map import coordinated_map
    from halo.data.pipeline.map_callable_pickler import pickle_map_callable
    from halo.data.pipeline.text_rows import build_text_batch_processor
    from tests.common.tokenizers import load_cached_tokenizer

    tokenizer = load_cached_tokenizer(sys.argv[1])
    process_batch = build_text_batch_processor(tokenizer, 4096, truncate=False)
    payload = pickle_map_callable(process_batch)
    rows = Dataset.from_dict({"text": ["Hello world.", "def f(x):\\n    return x", "  ▁ spaced  out "]})
    mapped = coordinated_map(rows, process_batch, desc="launch", num_proc=2, remove_columns=["text"], batched=True)
    print(json.dumps({
        "payload": hashlib.sha256(payload).hexdigest(),
        "fingerprint": mapped._fingerprint,
        "rebuilt": ForkingPickler.loads(payload)({"text": ["Hello world."]})["input_ids"][0].as_py(),
        "ids": [list(ids) for ids in mapped["input_ids"]],
    }))
    """
)


def test_a_captured_tokenizer_pickles_alike_in_every_launch(tmp_path):
    tokenizer = load_cached_tokenizer(GEMMA4_26B_A4B)
    launches = []
    for seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": seed, "HF_DATASETS_CACHE": str(tmp_path / f"launch-{seed}")}
        result = subprocess.run(
            [sys.executable, "-c", _LAUNCH, GEMMA4_26B_A4B], cwd=_REPO, env=env, capture_output=True, text=True
        )
        assert result.returncode == 0, result.stderr[-2000:]
        launches.append(json.loads(result.stdout.strip().splitlines()[-1]))
    first, second = launches
    assert first["payload"] == second["payload"]
    assert first["fingerprint"] == second["fingerprint"]
    assert first["rebuilt"] == tokenizer("Hello world.", add_special_tokens=False)["input_ids"] + [
        tokenizer.eos_token_id
    ]
    assert first["ids"] == second["ids"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
