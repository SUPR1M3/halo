#!/usr/bin/env python
"""The raw-text encode's faster paths give the ids the stock backend encode gives, and leave the tokenizer as they
found it: ``to_str()``, whose sha256 the reference kit records, and the map's content key, after a batch and after
an encode that raised. A tokenizer that fails a condition, Qwen3 and gpt-oss take the stock path."""

import hashlib

import pytest
from tokenizers import AddedToken, Regex, Tokenizer, models, normalizers, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.map_cache_key import _tokenizer_content_sig
from halo.data.pipeline.text_rows import build_text_batch_processor, encode_text_ids, resolve_literal_normalizer
from tests.common.models import GEMMA4_26B_A4B, GPT_OSS_20B, QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer

_MARKER = "▁"
_WORDS = ["a", "b", "c", "<eos>"]
_PROSE = [
    "The quick brown fox jumps over the lazy dog.  Two  spaces, then three   here.",
    "Photosynthesis converts light energy into chemical energy stored in glucose.\n\nNew paragraph.",
    "Die Katze schläft auf dem Sofa, während es draußen regnet.",
    "東京は日本の首都です。 العربية  हिन्दी",
    "def f(x):\n    return x ** 2  # squares\n\t\ttabs",
    "<p> <b>bold</b> </p>\n<a href='x'> </a>  >  </div> a> b >c",
    f"{_MARKER} {_MARKER}{_MARKER}  {_MARKER}a{_MARKER} b{_MARKER}{_MARKER}c   trailing   ",
    "<bos> special <eos> tokens <start_of_turn>user\nhi<end_of_turn>",
    "emoji 🚀🔥 and bytes \x00\x01 ​ zero-width",
]

_HARD_TEXTS = [
    "",
    " ",
    " " * 40,
    "  leading spaces",
    "trailing spaces  ",
    "a" + " " * 17 + "b",
    "\t\tx\n\n\ny \n \t ",
    "line one\r\nline two\r\n\r\n  indented\r\n",
    "def f(x):\n    if x >  1:\n\treturn x->y  # >> shift\n    return [x for x in range(3)]\n",
    "if (a>=b) {\n\treturn a->b;   }\n</script>  <script>",
    '<p> <b>bold</b> </p>\n<div  class="x"> &nbsp; </div>  > >  >>  </',
    "日本語のテキスト　全角スペース 中文 한국어  混合 text",
    "مرحبا بالعالم  النص العربي ١٢٣",
    "👋🏽 hello 👨\u200d👩\u200d👧 🇩🇪  done 🚀",
    f"already{_MARKER}marked {_MARKER}{_MARKER} x {_MARKER}",
    "combining e\u0301 zero\u200bwidth no\u00a0break",
    "private use \U000f0000 \U0010fffd z",
    "x" * 3000 + " y",
]


def _word_tokenizer(normalizer=None, added=()) -> PreTrainedTokenizerFast:
    """A word-level tokenizer whose normalizer marks spaces as Gemma's does, and whose pre-tokenizer cuts before each
    marker."""
    vocab = ["<unk>", *_WORDS, *(_MARKER + word for word in _WORDS), _MARKER]
    backend = Tokenizer(models.WordLevel({word: i for i, word in enumerate(vocab)}, unk_token="<unk>"))
    backend.normalizer = normalizers.Replace(" ", _MARKER) if normalizer is None else normalizer
    backend.pre_tokenizer = pre_tokenizers.Split(_MARKER, behavior="merged_with_next")
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", eos_token="<eos>")
    tokenizer.add_tokens(list(added))
    return tokenizer


def _state(tokenizer) -> tuple[str, str]:
    """The kit's tokenizer hash (sha256 of ``to_str()``) and the map's content key."""
    return hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest(), _tokenizer_content_sig(tokenizer)


class _RaisingText(str):
    def replace(self, *args):
        raise RuntimeError("encode failed")


def test_a_literal_replace_normalizer_is_applied_in_python_with_the_same_ids():
    tokenizer = _word_tokenizer()
    assert resolve_literal_normalizer(tokenizer) == (" ", _MARKER)
    texts = ["a b  c", " a", "a ", "b<eos> c", f"a{_MARKER}b"]
    assert encode_text_ids(tokenizer, texts, (" ", _MARKER)) == encode_text_ids(tokenizer, texts)


@pytest.mark.parametrize(
    ("normalizer", "added"),
    [
        (normalizers.NFC(), ()),
        (normalizers.Replace(Regex(" +"), _MARKER), ()),
        (normalizers.Sequence([normalizers.Replace(" ", _MARKER), normalizers.NFC()]), ()),
        (None, [AddedToken("a b", normalized=False)]),
        (None, [AddedToken(f"x{_MARKER}", normalized=False)]),
        (None, [AddedToken("<x>", lstrip=True, normalized=False)]),
        (None, [AddedToken("<x>", rstrip=True, normalized=False)]),
        (None, [AddedToken("xyz", single_word=True, normalized=False)]),
    ],
    ids=["nfc", "regex-replace", "sequence", "space-token", "marker-token", "lstrip", "rstrip", "single-word"],
)
def test_a_tokenizer_that_fails_a_condition_takes_the_stock_path(normalizer, added):
    tokenizer = _word_tokenizer(normalizer, added)
    assert resolve_literal_normalizer(tokenizer) is None
    texts = ["a b <x> c", " a b", "xyz a"]
    assert build_text_batch_processor(tokenizer, 64)({"text": texts}).column("input_ids").to_pylist() == [
        ids + [tokenizer.eos_token_id] for ids in encode_text_ids(tokenizer, texts)
    ]


def test_the_tokenizer_is_as_it_was_after_a_batch_and_after_an_encode_that_raised():
    tokenizer = _word_tokenizer()
    before = _state(tokenizer)
    build_text_batch_processor(tokenizer, 64)({"text": ["a b c", "c  b"]})
    assert _state(tokenizer) == before
    with pytest.raises(RuntimeError, match="encode failed"):
        encode_text_ids(tokenizer, ["a b", _RaisingText("c")], resolve_literal_normalizer(tokenizer))
    assert _state(tokenizer) == before
    assert tokenizer.backend_tokenizer.normalizer is not None


def test_gemma4_gives_the_stock_ids_on_difficult_text():
    tokenizer = load_cached_tokenizer(GEMMA4_26B_A4B)
    texts = [*_HARD_TEXTS, f"{tokenizer.eos_token} after  {tokenizer.eos_token}"]
    literal = resolve_literal_normalizer(tokenizer)
    stock = encode_text_ids(tokenizer, texts)
    assert encode_text_ids(tokenizer, texts, literal) == stock
    assert [encode_text_ids(tokenizer, [text], literal)[0] for text in texts] == stock


@pytest.mark.parametrize(
    ("name", "literal"), [(GEMMA4_26B_A4B, (" ", _MARKER)), (QWEN3_0_6B, None), (GPT_OSS_20B, None)]
)
def test_a_release_tokenizer_keeps_its_ids_and_its_state(name, literal):
    """Gemma 4 takes the Python normalizer; Qwen3 (NFC) and gpt-oss (none) take the stock path."""
    tokenizer = load_cached_tokenizer(name)
    assert resolve_literal_normalizer(tokenizer) == literal
    before = _state(tokenizer)
    stock = encode_text_ids(tokenizer, _PROSE)
    table = build_text_batch_processor(tokenizer, 4096, truncate=False)({"text": _PROSE})
    assert table.column("input_ids").to_pylist() == [ids + [tokenizer.eos_token_id] for ids in stock]
    assert _state(tokenizer) == before


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
