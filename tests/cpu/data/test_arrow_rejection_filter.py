#!/usr/bin/env python
"""The Arrow rejection filter keeps exactly the rows :func:`is_valid_example` keeps: :func:`valid_token_rows` on every
row shape a token map emits, and :func:`filter_rejected_rows` against the Python predicate it replaces."""

import random

import pyarrow as pa
import pytest
from datasets import Dataset, DatasetDict

from halo.data.pipeline.coordinated_map import coordinated_filter, filter_rejected_rows
from halo.data.pipeline.rejected_rows import holds_token_id_rows, is_valid_example, valid_token_rows

_EDGE_ROWS = [
    {"input_ids": [5, 6], "attention_mask": [1, 1]},
    {"input_ids": [0], "attention_mask": [0]},
    {"input_ids": [], "attention_mask": []},
    {"input_ids": None, "attention_mask": None},
    {"input_ids": [3], "attention_mask": None},
    {"input_ids": None, "attention_mask": [1]},
    {"input_ids": [4, 4, 4], "attention_mask": [0, 0, 0]},
    {"input_ids": [4, 4, 4], "attention_mask": [0, 0, 2]},
    {"input_ids": [9], "attention_mask": []},
    {"input_ids": [None], "attention_mask": [1]},
    {"input_ids": [7], "attention_mask": [None]},
    {"input_ids": [7, 8], "attention_mask": [None, 1]},
]


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    """A fresh coordinated-op cache: a stale hit would skip the filter under test."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


def _random_rows(seed: int, count: int) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for _ in range(count):
        length = rng.choice([0, 0, 1, 2, 5])
        ids = None if rng.random() < 0.05 else [rng.randrange(0, 50) for _ in range(length)]
        mask_shape = rng.random()
        if mask_shape < 0.1:
            mask = None
        elif mask_shape < 0.3:
            mask = [0] * length
        else:
            mask = [rng.choice([0, 1, 1]) for _ in range(length)]
        rows.append({"input_ids": ids, "attention_mask": mask})
    return [*_EDGE_ROWS, *rows]


def _as_bools(mask: list | None) -> list | None:
    return None if mask is None else [None if value is None else bool(value) for value in mask]


def _table(rows: list[dict], mask_type: pa.DataType | None = None, list_type=pa.list_) -> pa.Table:
    mask_type = mask_type or pa.int64()
    schema = pa.schema([("input_ids", list_type(pa.int32())), ("attention_mask", list_type(mask_type))])
    return pa.Table.from_pylist(rows, schema=schema)


def _expected(rows: list[dict]) -> list[bool]:
    return [is_valid_example(row) for row in rows]


@pytest.mark.parametrize("mask_type", [pa.int64(), pa.int8(), pa.uint8(), pa.bool_()])
@pytest.mark.parametrize("list_type", [pa.list_, pa.large_list])
def test_valid_token_rows_matches_the_python_predicate(mask_type, list_type):
    rows = _random_rows(0, 3000)
    if pa.types.is_boolean(mask_type):
        rows = [{**row, "attention_mask": _as_bools(row["attention_mask"])} for row in rows]
    assert valid_token_rows(_table(rows, mask_type, list_type)).to_pylist() == _expected(rows)


def test_valid_token_rows_reads_a_sliced_and_chunked_batch():
    """A worker's batch is a slice of a multi-chunk table: offsets must not shift a row's verdict onto its neighbour."""
    rows = _random_rows(1, 2000)
    table = pa.concat_tables([_table(rows[:700]), _table(rows[700:1300]), _table(rows[1300:])])
    for start, stop in ((0, len(rows)), (3, 1999), (650, 1350), (1299, 1301)):
        assert valid_token_rows(table.slice(start, stop - start)).to_pylist() == _expected(rows[start:stop])


def test_valid_token_rows_without_a_mask_column_judges_the_ids_alone():
    rows = [{"input_ids": ids} for ids in ([1], [], None, [0], [None])]
    table = pa.Table.from_pylist(rows, schema=pa.schema([("input_ids", pa.list_(pa.int64()))]))
    assert valid_token_rows(table).to_pylist() == _expected(rows)


def test_only_integer_list_columns_take_the_arrow_path():
    assert holds_token_id_rows(Dataset.from_list(_EDGE_ROWS[:2]))
    assert holds_token_id_rows(Dataset.from_list([{"input_ids": [1]}]))
    assert not holds_token_id_rows(Dataset.from_list([{"prompt": "hi"}]), "prompt")
    assert not holds_token_id_rows(Dataset.from_list([{"prompt": [{"role": "user", "content": "x"}]}]), "prompt")
    assert not holds_token_id_rows(Dataset.from_list([{"input_ids": [1], "attention_mask": ["x"]}]))
    assert not holds_token_id_rows(Dataset.from_list([{"text": "x"}]))


@pytest.mark.parametrize("num_proc", [1, 2])
def test_filter_rejected_rows_keeps_the_rows_the_python_filter_keeps(num_proc):
    rows = _random_rows(2, 2500)
    dataset = Dataset.from_list(rows)
    expected = coordinated_filter(dataset, is_valid_example, desc="python reference", num_proc=num_proc)
    kept = filter_rejected_rows(dataset, desc="arrow", num_proc=num_proc)
    assert kept.to_list() == expected.to_list()
    assert len(kept) == sum(_expected(rows))
    # Handed back unformatted, so a later map's new columns are read too.
    assert kept.format["type"] is None and kept._format_columns is None


def test_filter_rejected_rows_filters_each_split_of_a_dataset_dict():
    rows = _random_rows(3, 400)
    dataset = DatasetDict({"train": Dataset.from_list(rows), "test": Dataset.from_list(rows[::-1])})
    kept = filter_rejected_rows(dataset, desc="splits", num_proc=1)
    assert kept["train"].to_list() == [row for row in rows if is_valid_example(row)]
    assert kept["test"].to_list() == [row for row in rows[::-1] if is_valid_example(row)]


def test_filter_rejected_rows_judges_a_text_field_with_the_python_predicate():
    rows = [{"prompt": text} for text in ("keep", "", "  ", "also keep")]
    kept = filter_rejected_rows(Dataset.from_list(rows), "prompt", desc="text", num_proc=1)
    assert kept["prompt"] == ["keep", "also keep"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
