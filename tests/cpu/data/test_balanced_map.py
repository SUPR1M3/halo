#!/usr/bin/env python
"""A map balanced by text gives each worker contiguous ranges of equal text and writes what the plain map writes: the
same rows in the same order with the same values and features, under a cache name keyed on the row function. It
applies only to a per-row or batched map that drops every source column."""

import random

import pytest
from datasets import Dataset

from halo.data.pipeline.coordinated_map import _text_balanced_ranges, coordinated_map
from halo.data.pipeline.map_cache_key import CACHE_KEY_ATTR
from halo.data.pipeline.rejected_rows import build_rejection_row


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    """A fresh coordinated-op cache: a stale hit would skip the map under test."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


def _uneven_texts(seed: int = 0, count: int = 600) -> Dataset:
    """Long texts bunched at the start, empty and missing ones between: equal-row shards would end far apart."""
    rng = random.Random(seed)
    texts = []
    for i in range(count):
        roll = rng.random()
        if roll < 0.05:
            texts.append(None if roll < 0.02 else "")
        else:
            size = rng.randrange(2000, 6000) if i < count // 5 else rng.randrange(1, 300)
            texts.append(" ".join(f"w{rng.randrange(50)}" for _ in range(size // 4 + 1)))
    return Dataset.from_dict({"id": list(range(count)), "text": texts})


def _row_tokens(row):
    """A per-row map of the shape a tokenizing map has: ids from the text, a rejection row for no text."""
    text = row["text"]
    if not text:
        return build_rejection_row()
    ids = [int(word[1:]) + 1 for word in text.split()]
    return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def _batch_tokens(batch):
    """:func:`_row_tokens` as a batched map."""
    rows = [_row_tokens({"text": text}) for text in batch["text"]]
    return {key: [row[key] for row in rows] for key in ("input_ids", "attention_mask")}


def _offset_tokens(offset: int):
    def tokens(row):
        out = _row_tokens(row)
        return {**out, "input_ids": [i + offset for i in out["input_ids"]]}

    return tokens


def test_ranges_are_contiguous_in_order_and_split_the_text_evenly():
    rows = _uneven_texts()
    lengths = [len(text or "") for text in rows["text"]]
    for parts in (2, 4, 7, 64):
        ranges = _text_balanced_ranges(rows, "text", parts)
        starts, ends = ranges["start"], ranges["end"]
        assert starts[0] == 0 and ends[-1] == len(rows)
        assert all(end == start for end, start in zip(ends, starts[1:], strict=False))
        assert all(start < end for start, end in zip(starts, ends, strict=True))
        assert len(starts) <= parts
        share = sum(lengths) / parts
        # Each range ends on the first row that reaches its share, so it holds at most one row's text more.
        assert all(sum(lengths[start:end]) <= share + max(lengths) for start, end in zip(starts, ends, strict=True))


def test_ranges_of_a_filtered_dataset_follow_its_rows_not_its_table():
    rows = _uneven_texts().select(range(599, -1, -2))
    ranges = _text_balanced_ranges(rows, "text", 4)
    assert ranges["start"][0] == 0 and ranges["end"][-1] == len(rows) == 300


@pytest.mark.parametrize("num_proc", [2, 4])
@pytest.mark.parametrize("filtered", [False, True], ids=["table", "index-mapped"])
@pytest.mark.parametrize(
    ("fn", "batched"), [(_row_tokens, {}), (_batch_tokens, {"batched": True})], ids=["row", "batch"]
)
def test_a_balanced_map_writes_what_the_plain_map_writes(num_proc, filtered, fn, batched):
    rows = _uneven_texts()
    if filtered:
        rows = rows.select(range(0, len(rows), 3))
    plain = coordinated_map(rows, _row_tokens, desc="plain", num_proc=1, remove_columns=rows.column_names)
    balanced = coordinated_map(
        rows, fn, desc="balanced", num_proc=num_proc, balance_by="text", remove_columns=rows.column_names, **batched
    )
    assert balanced.features == plain.features
    assert balanced.with_format("arrow")[:] == plain.with_format("arrow")[:]


def test_the_cache_name_follows_the_row_function():
    rows = _uneven_texts(count=200)
    names = {}
    for offset in (0, 1, 0):
        mapped = coordinated_map(
            rows, _offset_tokens(offset), desc="key", num_proc=2, balance_by="text", remove_columns=rows.column_names
        )
        names.setdefault(offset, set()).add(getattr(mapped, CACHE_KEY_ATTR))
        assert mapped["input_ids"][5] == [i + offset for i in _row_tokens(rows[5])["input_ids"]]
    assert len(names[0]) == 1 and names[0] != names[1]


def test_a_balanced_map_refuses_other_map_arguments():
    rows = _uneven_texts(count=50)
    with pytest.raises(ValueError, match="balances only a map that drops every source column"):
        coordinated_map(rows, _row_tokens, num_proc=2, balance_by="text", remove_columns=["text"])
    with pytest.raises(ValueError, match="balances only a map"):
        coordinated_map(
            rows,
            _batch_tokens,
            num_proc=2,
            balance_by="text",
            remove_columns=rows.column_names,
            batched=True,
            batch_size=8,
        )


@pytest.mark.parametrize(("num_proc", "column"), [(1, "text"), (2, "id")], ids=["one-process", "not-a-string"])
def test_balance_by_is_ignored_where_it_cannot_apply(num_proc, column):
    rows = _uneven_texts(count=100)
    plain = coordinated_map(rows, _row_tokens, desc="plain", num_proc=1, remove_columns=rows.column_names)
    other = coordinated_map(
        rows, _row_tokens, desc="other", num_proc=num_proc, balance_by=column, remove_columns=rows.column_names
    )
    assert other.with_format("arrow")[:] == plain.with_format("arrow")[:]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
