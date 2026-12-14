#!/usr/bin/env python
"""The raw-text batch map returns an Arrow table in the types ``datasets`` infers for the list output it replaced
(``input_ids`` list<int32>, ``attention_mask`` list<int8> on the same offsets), so the cache file a map writes is the
list output's, byte for byte, through the plain map and through a worker's map of balanced ranges."""

import functools
import hashlib

import pyarrow as pa
import pytest
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.coordinated_map import _RANGES_PER_WORKER, _map_ranges, _text_balanced_ranges
from halo.data.pipeline.text_rows import build_text_batch_processor, encode_text_ids
from tests.common.models import GEMMA4_26B_A4B, GPT_OSS_20B, QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer

_WORDS = ["<eos>", "a", "b", "c", "d"]
_SCHEMA = pa.schema([("input_ids", pa.list_(pa.int32())), ("attention_mask", pa.list_(pa.int8()))])
_PROSE = [
    "The quick brown fox jumps over the lazy dog. ",
    "Photosynthesis converts light energy into chemical energy stored in glucose.\n\n",
    "Die Katze schläft auf dem Sofa, während es draußen regnet. ",
    "東京は日本の首都です。 ",
    "def f(x):\n    return x ** 2  # squares\n",
]


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


def _word_tokenizer() -> PreTrainedTokenizerFast:
    backend = Tokenizer(models.WordLevel({word: i for i, word in enumerate(["<unk>", *_WORDS])}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", eos_token="<eos>")


def _list_output(tokenizer, max_length: int, truncate: bool, append_eos: bool = True):
    """The batch map as it returned Python lists, whose column types ``datasets`` inferred: the reference."""
    eos_id = tokenizer.eos_token_id
    cap = (max_length - 1 if append_eos else max_length) if truncate else None
    tail = [eos_id] if append_eos else []

    def process_batch(batch):
        texts = [text for text in batch.get("text") or [] if isinstance(text, str) and text]
        input_ids = [row for ids in encode_text_ids(tokenizer, texts) if (row := ids[:cap] + tail)]
        return {"input_ids": input_ids, "attention_mask": [[1] * len(ids) for ids in input_ids]}

    return process_batch


def _word_rows() -> Dataset:
    """A first batch and a first range with no kept row, documents past 64 ids, blanks of no ids and non-strings."""
    texts = [""] * 60
    for i in range(240):
        if i % 9 == 0:
            texts.append(None)
        elif i % 13 == 0:
            texts.append("   ")
        else:
            texts.append(" ".join(_WORDS[1 + (i * j) % 4] for j in range(1 + (i * 7) % 100)))
    return Dataset.from_dict({"id": list(range(len(texts))), "text": texts})


def _prose_rows() -> Dataset:
    texts = ["".join(_PROSE[(i + j) % len(_PROSE)] for j in range(1 + i % 40)) for i in range(120)]
    return Dataset.from_dict({"text": ["", *texts[:60], None, *texts[60:]]})


def _written(rows: Dataset, fn, path, balanced: bool) -> tuple[Dataset, str]:
    """The map's dataset and the sha256 of the cache file it wrote; ``balanced`` maps one worker's ranges."""
    if balanced:
        ranges = _text_balanced_ranges(rows, "text", 2 * _RANGES_PER_WORKER)
        mapped = ranges.map(
            functools.partial(_map_ranges, rows=rows, fn=fn, batched=True),
            batched=True,
            batch_size=1,
            remove_columns=["start", "end"],
            cache_file_name=str(path),
            new_fingerprint="text-map",
        )
    else:
        mapped = rows.map(
            fn,
            batched=True,
            batch_size=50,
            remove_columns=rows.column_names,
            cache_file_name=str(path),
            new_fingerprint="text-map",
        )
    return mapped, hashlib.sha256(path.read_bytes()).hexdigest()


def _assert_writes_the_list_output(tmp_path, tokenizer, rows, max_length, truncate, balanced, append_eos=True):
    arrow_fn = build_text_batch_processor(tokenizer, max_length, truncate=truncate, append_eos=append_eos)
    reference_fn = _list_output(tokenizer, max_length, truncate, append_eos)
    mapped, written = _written(rows, arrow_fn, tmp_path / "arrow.arrow", balanced)
    reference, expected = _written(rows, reference_fn, tmp_path / "lists.arrow", balanced)
    assert mapped.data.table.schema.remove_metadata() == _SCHEMA
    assert mapped.features == reference.features
    assert mapped["input_ids"] == reference["input_ids"]
    assert mapped["attention_mask"] == reference["attention_mask"]
    assert written == expected


@pytest.mark.parametrize("balanced", [False, True], ids=["plain", "balanced"])
@pytest.mark.parametrize(("truncate", "append_eos"), [(True, True), (False, True), (True, False)])
def test_the_arrow_output_writes_the_list_output_file(tmp_path, balanced, truncate, append_eos):
    rows = _word_rows()
    _assert_writes_the_list_output(tmp_path, _word_tokenizer(), rows, 64, truncate, balanced, append_eos)


@pytest.mark.parametrize("balanced", [False, True], ids=["plain", "balanced"])
@pytest.mark.parametrize("truncate", [True, False], ids=["truncated", "untruncated"])
@pytest.mark.parametrize("name", [GEMMA4_26B_A4B, QWEN3_0_6B, GPT_OSS_20B])
def test_a_release_tokenizer_writes_the_list_output_file(tmp_path, name, truncate, balanced):
    tokenizer = load_cached_tokenizer(name)
    _assert_writes_the_list_output(tmp_path, tokenizer, _prose_rows(), 64, truncate, balanced)


@pytest.mark.parametrize(
    "texts", [[], ["", None, 5], ["   ", "\n"]], ids=["empty-batch", "all-rejected", "no-ids-without-eos"]
)
def test_a_batch_that_keeps_no_row_is_an_empty_table_of_the_schema(texts):
    table = build_text_batch_processor(_word_tokenizer(), 64, append_eos=False)({"text": texts})
    assert table.num_rows == 0
    assert table.schema == _SCHEMA


def test_a_document_of_no_ids_keeps_only_its_eos():
    table = build_text_batch_processor(_word_tokenizer(), 64)({"text": ["   ", "a b"]})
    assert table.to_pydict() == {"input_ids": [[1], [2, 3, 1]], "attention_mask": [[1], [1, 1, 1]]}
    assert table.schema == _SCHEMA


def test_ranges_of_a_dict_map_are_extended_as_lists():
    """A per-row or chat map still returns columns of Python values over the ranges, in order."""
    rows = Dataset.from_dict({"text": ["a", "b b", "c c c"]})
    ranges = {"start": [0, 2], "end": [2, 3]}
    batched = _map_ranges(ranges, rows, lambda batch: {"n": [len(text) for text in batch["text"]]}, batched=True)
    per_row = _map_ranges(ranges, rows, lambda row: {"n": len(row["text"])}, batched=False)
    assert batched == per_row == {"n": [1, 3, 5]}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
