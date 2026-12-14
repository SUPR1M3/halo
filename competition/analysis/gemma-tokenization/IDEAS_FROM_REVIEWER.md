# Optimization ideas (reviewer session)

## For opt-gemma (CPU, within budget) — untested, from code reading and the night log

1. Batched map in each worker: `batched=True` and one `tokenizer(texts, ...)` call per batch, with
   TOKENIZERS_PARALLELISM off. It removes the per-row Python call overhead of the transformers `__call__` and the
   per-row dict building. ids stay identical (same encode per text). Expected: part of the ~2.8 s per-text base cost.
2. Build `attention_mask` and the EOS append with Arrow/NumPy on the batch, not `[1] * len(ids)` per row. Python lists
   of ints are slow to convert to Arrow.
3. Shard tail: workers sit idle 0.3-2.6 s at the end of the map because contiguous shards have different total text
   length. Split the dataset into more shards than workers (for example 4 per worker) and run them in order through
   a pool, then concatenate in order. Row order and batch digests stay the same.
4. Sample load: read the parquet with pyarrow's multithreaded reader if the load is still serial inside the clock.
5. Data-processing row: the same Arrow filter and pickler help there too; check that packing also works on Arrow
   batches (list_flatten + offsets) and not on Python lists.

## For other tracks / categories — untested

1. opt-hf, tokenization or data processing for Qwen3: the Arrow filter and the C pickler are model-agnostic, so the
   same change can be measured on the Qwen rows for more modularity points (only if one submission can cover
   several rows; check the rules).
2. SFT step time (GPU): look at where packed sequences are padded or copied between steps; loss computation with
   chunked or fused cross-entropy for the 262K Gemma vocabulary (the logits for a 262K vocabulary are very large).

## Needs more budget (Suraj reviews in the morning)

(ideas that look strongly viable but would push the Modal balance below $15)

1. SFT step-time measurement for gemma4-26b-a4b-sft-ep2 on 2 GPUs with a chunked cross-entropy for the 262K
   vocabulary. Needs a full 1k-32k sweep at batch 1 and max batch, 3+ repeats: several GPU-hours, more than the
   ~$11 headroom on Modal. Could use the $150 Hugging Face credits (HF Jobs) instead.
