"""How a multi-worker map's callable reaches its workers. A pool started by fork copies the parent's memory, so its
workers look the callable up by key in a table they inherit. Any other pool gets its pickle: dill for the callable
itself, the C pickler for each object it captures that the C pickler takes whole. A captured tokenizer holds its
vocabulary and merges as Python objects too, which dill's pure-Python pickler walks about nine times slower."""

import functools
import pickle
import types
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import multiprocess
from multiprocess.reduction import ForkingPickler

# Packages whose objects stay in the dill stream: builtin values and containers (a container may hold a closure the C
# pickler refuses), dill's own helpers, and classes defined in the main script, which dill pickles by value.
_DILL_STREAM_PACKAGES = frozenset({"builtins", "dill", "__main__"})

# The callables of the maps running in this process, by key. A pool forked while one is held gives its workers a copy.
_held_for_forked_workers: dict[str, Callable] = {}

# Kept for dill, whose by-value pickling of these the C pickler does not do.
_DILL_ONLY_TYPES = (
    type,
    types.FunctionType,
    types.BuiltinFunctionType,
    types.MethodType,
    types.ModuleType,
    types.CodeType,
    types.CellType,
    functools.partial,
)


class _CapturePickler(ForkingPickler):
    def reducer_override(self, obj):
        package = type(obj).__module__.partition(".")[0]
        if isinstance(obj, _DILL_ONLY_TYPES) or package in _DILL_STREAM_PACKAGES:
            return NotImplemented
        try:
            payload = pickle.dumps(obj, protocol=self.proto)
        except Exception:  # anything the C pickler cannot take whole falls back to dill
            return NotImplemented
        # The C pickler names a main-script function or class, which a spawned worker may not hold; dill copies it.
        if b"__main__" in payload:
            return NotImplemented
        return pickle.loads, (payload,)


def pickle_map_callable(fn: Callable) -> bytes:
    """``fn`` pickled for ``ForkingPickler.loads``, the pickler a map's task queue uses."""
    return bytes(_CapturePickler.dumps(fn))


def load_inherited_map_callable(key: str) -> Callable:
    """The callable the parent held under ``key`` when it forked this worker."""
    try:
        return _held_for_forked_workers[key]
    except KeyError:
        raise RuntimeError(
            f"This process holds no map callable {key!r}: a key reaches only the workers of a pool forked while its map "
            "ran, and any other pool gets the callable's pickle."
        ) from None


@contextmanager
def held_for_forked_workers(fn: Callable, cache_key: str) -> Iterator[str | None]:
    """When pools start by fork, ``fn`` held for the ``with`` block under a key built from ``cache_key``, its map's
    content-derived cache name, and the key yielded: a task sends it instead of ``fn``'s pickle, and ``datasets``
    fingerprints the map from it. Otherwise ``None``, with nothing held."""
    if multiprocess.get_start_method() != "fork":
        yield None
        return
    index = 0
    while f"{cache_key}#{index}" in _held_for_forked_workers:
        index += 1
    key = f"{cache_key}#{index}"
    _held_for_forked_workers[key] = fn
    try:
        yield key
    finally:
        del _held_for_forked_workers[key]
