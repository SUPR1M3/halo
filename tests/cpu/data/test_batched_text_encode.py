#!/usr/bin/env python
"""The batched raw-text map gives each document the ids ``tokenizer(text, add_special_tokens=False,
truncation=False)`` gives it, through one backend call for a plain fast tokenizer and per text otherwise, with the
per-row map's EOS and truncation; it leaves out the rows the rejection filter dropped, so ``tokenize_dataset`` keeps
the same rows, reports the same rejected count and refuses a split that loses every row."""

import logging

import pytest
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.text_rows import build_text_batch_processor, encode_text_ids
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset

_WORDS = ["<eos>", "a", "b", "c", "d"]


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    """A fresh coordinated-op cache: a stale hit would skip the map under test."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


def _word_tokenizer(**kwargs) -> PreTrainedTokenizerFast:
    backend = Tokenizer(models.WordLevel({word: i for i, word in enumerate(["<unk>", *_WORDS])}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", eos_token="<eos>", **kwargs)


class _CallOverridingTokenizer(PreTrainedTokenizerFast):
    """A fast tokenizer whose ``__call__`` changes the ids, so the backend shortcut would be wrong."""

    def __call__(self, text, **kwargs):
        encoded = super().__call__(text, **kwargs)
        encoded["input_ids"] = [*encoded["input_ids"], 0]
        return encoded


def _per_text(tokenizer, texts):
    return [tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"] for text in texts]


def test_a_plain_fast_tokenizer_skips_the_per_text_call(monkeypatch):
    tokenizer = _word_tokenizer()

    def per_text_call(*args, **kwargs):
        raise AssertionError("encoded through tokenizer(text), not the backend batch")

    monkeypatch.setattr(tokenizer, "_encode_plus", per_text_call)
    texts = ["a b c", "d", "a a a a"]
    assert encode_text_ids(tokenizer, texts) == _per_text(_word_tokenizer(), texts)


def test_truncation_left_on_the_backend_by_an_earlier_call_does_not_cut_the_ids():
    tokenizer = _word_tokenizer()
    tokenizer.backend_tokenizer.enable_truncation(2)  # as a caller of the backend itself could leave it
    assert encode_text_ids(tokenizer, ["a b c d"]) == [[2, 3, 4, 5]]


def test_split_special_tokens_follows_the_tokenizer_not_an_earlier_call():
    texts = ["a <eos> b"]
    ids = {}
    for split in (False, True):
        tokenizer = _word_tokenizer(split_special_tokens=split)
        tokenizer(texts, split_special_tokens=not split)  # leaves the opposite setting on the backend
        ids[split] = encode_text_ids(tokenizer, texts)
        assert ids[split] == _per_text(tokenizer, texts)
    assert ids[False] != ids[True]


def test_a_tokenizer_with_its_own_call_is_called_per_text():
    backend = _word_tokenizer().backend_tokenizer
    tokenizer = _CallOverridingTokenizer(tokenizer_object=backend, unk_token="<unk>", eos_token="<eos>")
    texts = ["a b", "c"]
    assert encode_text_ids(tokenizer, texts) == [[2, 3, 0], [4, 0]]


@pytest.mark.parametrize(
    ("max_length", "truncate", "append_eos", "expected"),
    [
        (3, True, True, [[2, 3, 1], [1], [5, 1]]),
        (3, True, False, [[2, 3, 4], [5]]),
        (3, False, True, [[2, 3, 4, 5, 2, 1], [1], [5, 1]]),
    ],
    ids=["eos-keeps-its-slot", "no-eos", "untruncated"],
)
def test_the_batch_map_keeps_the_row_map_rules_and_leaves_rejected_rows_out(
    max_length, truncate, append_eos, expected
):
    """No text, a non-string and a blank text are rejected; a text of no ids is kept only with its EOS."""
    process = build_text_batch_processor(_word_tokenizer(), max_length, truncate=truncate, append_eos=append_eos)
    out = process({"text": ["", "a b c d a", None, "   ", "d", 5]})
    assert out.to_pydict() == {"input_ids": expected, "attention_mask": [[1] * len(ids) for ids in expected]}


def test_a_batch_without_the_text_column_keeps_no_row():
    out = build_text_batch_processor(_word_tokenizer(), 8)({"body": ["a", "b"]})
    assert out.to_pydict() == {"input_ids": [], "attention_mask": []}


def _texts() -> Dataset:
    """Rejected rows bunched first, so the first worker's first batches keep nothing, then mixed."""
    words = ["a", "b", "c", "d"]
    texts = [""] * 1200 + [
        None if i % 7 == 0 else ("" if i % 11 == 0 else f"{words[i % 4]} {words[i % 3]}") for i in range(1800)
    ]
    return Dataset.from_dict({"id": list(range(len(texts))), "text": texts})


def _config(num_proc: int) -> PreprocessingConfig:
    return PreprocessingConfig(
        model_name_or_path="word-level", mode="text", max_length=64, tokenizer_backend="hf", num_proc=num_proc
    )


@pytest.mark.parametrize("num_proc", [1, 2, 4])
def test_tokenize_dataset_keeps_the_rows_the_filter_kept_and_reports_the_rest(caplog, num_proc):
    rows = _texts()
    tokenizer = _word_tokenizer()
    expected = [
        ids + [tokenizer.eos_token_id] for ids in _per_text(tokenizer, [text for text in rows["text"] if text])
    ]
    with caplog.at_level(logging.INFO, logger="halo.data.pipeline.rejected_rows"):
        tokenized = tokenize_dataset(rows, tokenizer, _config(num_proc))
    assert tokenized["input_ids"] == expected
    assert tokenized["attention_mask"] == [[1] * len(ids) for ids in expected]
    assert f"Filtered out {len(rows) - len(expected)}/{len(rows)} examples" in caplog.text


@pytest.mark.parametrize("num_proc", [1, 2])
def test_tokenize_dataset_refuses_a_split_that_loses_every_row(num_proc):
    rows = Dataset.from_dict({"text": ["", None, ""] * 40})
    with pytest.raises(
        ValueError, match=r"Every example in the 'train' split was dropped during tokenization \(120 → 0\)"
    ):
        tokenize_dataset(rows, _word_tokenizer(), _config(num_proc))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
