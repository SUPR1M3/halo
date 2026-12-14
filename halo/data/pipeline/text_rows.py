"""Text row processors: the per-row chat render and tokenization a coordinated map runs over a text corpus."""

import functools
import json
import logging
from collections.abc import Callable
from typing import Any

import pyarrow as pa
from transformers import PreTrainedTokenizer, PreTrainedTokenizerBase, TokenizersBackend
from transformers.tokenization_utils_base import PaddingStrategy, TruncationStrategy

from halo.data.chat_render import (
    render_chat_template,
    render_conversation,
    tokenize_rendered,
    tokenize_training_conversation,
)
from halo.data.conversation import (
    TEMPLATE_COLUMN_KNOBS,
    chat_template_kwargs,
    reject_image_content,
    resolve_json_value,
)
from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.models.introspection.context_window import is_bounded_length

logger = logging.getLogger(__name__)

_TEXT_RENDER_KNOBS = (
    "conversation_field",
    "system_prompt",
    "model_supports_system_role",
    "interleaved_thinking",
    *TEMPLATE_COLUMN_KNOBS,
)


def text_render_kwargs(args) -> dict[str, Any]:
    """One dict for a text renderer and its map-cache key, so the key cannot miss a knob the render reads."""
    return {name: getattr(args, name) for name in _TEXT_RENDER_KNOBS}


def render_row_conversation(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> str:
    """``add_generation_prompt`` drops the final message: on the generation-eval path the trailing assistant turn is
    the reference answer to regenerate."""
    conversation = resolve_json_value(row[conversation_field])
    if add_generation_prompt:
        conversation = conversation[:-1]

    return render_conversation(
        tokenizer,
        conversation,
        row,
        conversation_field=conversation_field,
        system_prompt=system_prompt,
        model_supports_system_role=model_supports_system_role,
        add_generation_prompt=add_generation_prompt,
        interleaved_thinking=interleaved_thinking,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )


def tokenize_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
):
    """One row's whole conversation as an untruncated training row (:func:`tokenize_training_conversation`)."""
    return tokenize_training_conversation(
        tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )


def prepare_generative_row(row, tokenizer, max_length, tools_field=None, reasoning_effort_field=None):
    """``row["prompt"]`` messages to a tokenized, padded generation prompt, capped at a bounded ``max_length``."""
    reject_image_content(row["prompt"], "prompt field 'prompt'")
    constructed_prompt = render_chat_template(
        tokenizer,
        row["prompt"],
        add_generation_prompt=True,
        **chat_template_kwargs(
            row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
        ),
    )
    # An unset cap means no cap: HF resolves `truncation=True, max_length=None` to the model_max_length.
    return tokenize_rendered(
        tokenizer,
        constructed_prompt,
        for_generation=True,
        truncation=is_bounded_length(max_length),
        padding=True,
        max_length=max_length,
    )


def build_chat_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    *,
    eos_token_ids: frozenset[int],
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A row map that chat-templates and tokenizes; a row over ``max_length`` becomes the typed rejection row.
    ``eos_token_ids`` are the model's terminators, which decide whether a training row's last turn is closed."""
    none_example = build_rejection_row(tokenizer, truncation=True, padding=False, max_length=max_length)
    knobs = {
        "conversation_field": conversation_field,
        "system_prompt": system_prompt,
        "model_supports_system_role": model_supports_system_role,
        "interleaved_thinking": interleaved_thinking,
        "tools_field": tools_field,
        "reasoning_effort_field": reasoning_effort_field,
    }
    # Partials: the map's cache key reads a partial's bound arguments and skips a dict a closure captures.
    render_prompt = functools.partial(
        render_row_conversation, tokenizer=tokenizer, add_generation_prompt=True, **knobs
    )
    tokenize_row = functools.partial(tokenize_training_row, tokenizer=tokenizer, eos_token_ids=eos_token_ids, **knobs)

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        if add_generation_prompt:
            # Generation prompts must not end with a tokenizer-appended turn terminator (Zaya-style).
            tokenized = tokenize_rendered(
                tokenizer, render_prompt(row), for_generation=True, truncation=False, padding=False
            )
        else:
            tokenized = tokenize_row(row)
        if len(tokenized["input_ids"]) > max_length:
            return none_example.copy()
        return tokenized

    return process_row


def _encodes_through_backend(tokenizer: PreTrainedTokenizer) -> bool:
    """Whether ``tokenizer(text, add_special_tokens=False, truncation=False)`` is its Rust backend's encode of
    ``text``: a ``TokenizersBackend`` whose call path no class replaces. ``type`` reads the real class, which a proxy
    such as the gigatoken backend's hides behind ``__class__``."""
    kind = type(tokenizer)
    return (
        issubclass(kind, TokenizersBackend)
        and kind.__call__ is PreTrainedTokenizerBase.__call__
        and kind._encode_plus is TokenizersBackend._encode_plus
        and not hasattr(kind, "_switch_to_input_mode")
    )


def resolve_literal_normalizer(tokenizer: PreTrainedTokenizer) -> tuple[str, str] | None:
    """``(pattern, content)`` when the backend's normalizer is one ``Replace`` of a literal string, which
    ``str.replace`` reproduces before the encode: the backend matches added tokens on the raw text, so none may hold
    either string or strip or bound on whitespace. ``None`` for any other tokenizer."""
    if not _encodes_through_backend(tokenizer):
        return None
    backend = tokenizer.backend_tokenizer
    if backend.normalizer is None:
        return None
    state = json.loads(backend.normalizer.__getstate__())
    if state.get("type") != "Replace" or not state["pattern"].get("String"):
        return None
    pattern, content = state["pattern"]["String"], state["content"]
    for token in backend.get_added_tokens_decoder().values():
        if token.lstrip or token.rstrip or token.single_word or pattern in token.content or content in token.content:
            return None
    return pattern, content


def encode_text_ids(
    tokenizer: PreTrainedTokenizer, texts: list[str], literal_normalizer: tuple[str, str] | None = None
) -> list[list[int]]:
    """The ids ``tokenizer(text, add_special_tokens=False, truncation=False)`` gives each of ``texts``. A plain fast
    tokenizer encodes them in one backend call that tracks no offsets, after setting the backend state that call
    sets; any other tokenizer is called per text. ``literal_normalizer``, from :func:`resolve_literal_normalizer`,
    runs the normalizer as ``str.replace`` with the backend's own off for the call and restored after it, also on an
    error: the Rust normalizer keeps an alignment per byte, which the ids never read."""
    if not _encodes_through_backend(tokenizer):
        return [tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"] for text in texts]
    tokenizer.set_truncation_and_padding(
        PaddingStrategy.DO_NOT_PAD, TruncationStrategy.DO_NOT_TRUNCATE, None, 0, None, None
    )
    backend = tokenizer.backend_tokenizer
    backend.encode_special_tokens = tokenizer.split_special_tokens
    if literal_normalizer is None:
        return [encoding.ids for encoding in backend.encode_batch_fast(texts, add_special_tokens=False)]
    pattern, content = literal_normalizer
    normalizer = backend.normalizer
    try:
        backend.normalizer = None
        encodings = backend.encode_batch_fast(
            [text.replace(pattern, content) for text in texts], add_special_tokens=False
        )
    finally:
        backend.normalizer = normalizer
    return [encoding.ids for encoding in encodings]


def build_text_batch_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
) -> Callable[[dict[str, list]], pa.Table]:
    """Batched map for raw-text (pretraining) documents, encoded by :func:`encode_text_ids`: a trailing EOS per
    document so packing keeps boundaries. It leaves out the rows :func:`is_valid_example` would drop, a document with
    no text or no ids, so no filter pass follows it. ``truncate=False`` when packing leaves the overflow to the
    strategy (``bfd_split`` keeps it, ``bfd`` drops it). It returns Arrow in the types ``datasets`` stores these
    columns as, so the map writes no Python int."""
    eos_id = tokenizer.eos_token_id
    add_eos = append_eos and eos_id is not None
    # Reserve the last slot for EOS before appending, so an at/over-max_length doc keeps its EOS.
    cap = (max_length - 1 if add_eos else max_length) if truncate else None
    tail = [eos_id] if add_eos else []
    literal_normalizer = resolve_literal_normalizer(tokenizer)
    if literal_normalizer is not None:
        logger.info("Encoding with the normalizer's Replace%r applied as str.replace.", literal_normalizer)

    def process_batch(batch: dict[str, list]) -> pa.Table:
        texts = [text for text in batch.get(text_field) or [] if isinstance(text, str) and text]
        rows = [row for ids in encode_text_ids(tokenizer, texts, literal_normalizer) if (row := ids[:cap] + tail)]
        input_ids = pa.array(rows, type=pa.list_(pa.int32()))
        ones = pa.repeat(pa.scalar(1, pa.int8()), len(input_ids.values))
        return pa.table({"input_ids": input_ids, "attention_mask": pa.ListArray.from_arrays(input_ids.offsets, ones)})

    return process_batch
