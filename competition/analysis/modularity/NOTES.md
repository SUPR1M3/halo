# Modularity: the tokenize-stage changes on every model's CPU rows (local only)

The organizers' answer: submit in one track, the one with the largest gain; gains on other models count toward the
modularity score. This file checks every `*-tokenization-cpu16` row.

## 1. The rows

Every `*-tokenization-cpu16` and `*-data-processing-cpu16` row in `scripts/benchmarks/reference/rows.yaml` inherits
`<<: *preparation_row` and overrides only category, method, unit, model, fits and notes. So every one runs
`scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml`, which sets `tokenizer_backend: hf`, on the same
100,000-row FineWeb-Edu sample with `HALO_DATASET_NUM_PROC=16`. Only the tokenizer differs.

| tokenization row | model @ revision |
|---|---|
| gemma4-26b-a4b-tokenization-cpu16 | google/gemma-4-26B-A4B-it @ 4d7ae498 |
| gpt-oss-20b-tokenization-cpu16 | openai/gpt-oss-20b @ 6cee5e81 |
| mistral-small-4-tokenization-cpu16 | mistralai/Mistral-Small-4-119B-2603 @ a11f36be |
| nemotron-3.5-lightning-tokenization-cpu16 | nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 @ a9904d24 |
| inkling2-small-tokenization-cpu16 | thinkingmachines/Inkling-2-Small @ 885d78bf |
| qwen3-4b-tokenization-cpu16 | Qwen/Qwen3-4B-Instruct-2507 @ cdbee75f |
| muse-glimmer-30b-tokenization-cpu16 | meta-models/Muse-Glimmer-30B @ 1297fd7d |
| muse-spark-open-tokenization-cpu16 | unsloth/Muse-Spark-Open-816B-A42B @ 49cade7b |

## 2. Fast checks per tokenizer

Loaded with `AutoTokenizer.from_pretrained` from each row's tokenizer files at its revision, as the kit loads them. On
the M2, one process. Pickle times are the best of 3: dill is the pickle the base code sends to the map workers, C is
`pickle.dumps` (what `pickle_map_callable` uses for a captured tokenizer). Encode rate: one thread, the first 2,000
sample documents, `backend.encode`, one measurement.

| tokenizer | class | BPE merges | normalizer | pre-tokenizer | splits words | Python-side tables | dill s | C s | pickle MB | literal normalizer | encode M tok/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Gemma 4 | GemmaTokenizer | 514,906 | Replace(" " -> "▁") | Split(" "), never fires | no | `_merges` 514,906, `_vocab` 262,144 | 3.00 | 0.38 | 26 | qualifies | 0.79 |
| gpt-oss-20b | TokenizersBackend | 446,189 | none | Seq[Split(regex), ByteLevel] | yes | none | 0.11 | 0.10 | 12 | no | 0.84 |
| Mistral Small 4 | TokenizersBackend | 269,443 | none | Seq[Split(regex), ByteLevel] | yes | none | 0.08 | 0.06 | 7 | no | 0.89 |
| Nemotron 3.5 Lightning | TokenizersBackend | 269,443 | none | Seq[Split(regex), ByteLevel] | yes | none | 0.08 | 0.06 | 7 | no | 0.90 |
| Inkling 2 Small | TokenizersBackend | 424,413 | none | Seq[Split(regex), ByteLevel] | yes | none | 0.10 | 0.10 | 11 | no | 0.89 |
| Qwen3-4B | Qwen2Tokenizer | 151,387 | NFC | Seq[Split(regex), ByteLevel] | yes | `_merges` 151,387, `_vocab` 151,643 | 1.03 | 0.10 | 10 | no | 0.69 |
| Muse Glimmer 30B | TokenizersBackend | 439,802 | none | Seq[Split(regex), ByteLevel] | yes | `_extra_special_tokens` 2,048 | 0.16 | 0.11 | 12 | no | 0.82 |
| Muse Spark Open | TokenizersBackend | 439,802 | none | Seq[Split(regex), ByteLevel] | yes | none | 0.15 | 0.10 | 12 | no | 0.88 |

What it means for the three changes:
- Arrow rejection filter: applies to all 8. It removes a per-row Python cost that does not depend on the tokenizer
  (5.3 s of the Gemma base's 35.6 s clock on Modal, one launch of attempt 3).
- C pickler: matters only where the tokenizer object holds big Python tables: Gemma 4 (dill 3.0 s) and Qwen3 (1.0 s).
  The six `TokenizersBackend` tokenizers pickle in 0.06 to 0.16 s either way, so the change is neutral there.
- Literal normalizer: only Gemma 4 qualifies. The others have no normalizer or `NFC`, and are left alone.
- Gemma 4 is also the only tokenizer whose pre-tokenizer does not split words (its BPE word cache never hits).

## 3. Which rows could beat Gemma's 1.409x (Modal run 2)

Answer after the A/Bs in section 4: none. At the same local settings Gemma gains +43.8%, gpt-oss +30.4%, Qwen3
+27.7%.

None is likely to. Gemma gets all three changes, and on Linux the pickler alone gave 1.228x for it (Modal run 3). The
six `TokenizersBackend` rows get only the filter; Qwen3 gets the filter and a third of Gemma's pickle saving. The A/Bs
below cover the two classes: Qwen3 (filter and pickler) and gpt-oss-20b (filter only).

## 4. Local A/Bs (stage_mp.py, 4 workers, 30 s cooldowns, 1 warm-up + 5 interleaved pairs, under caffeinate)

Base = stock, head = the three changes. Kit digests computed with the kit's own `digest_rows`.

| row | base median tokens/s (range, spread) | head median tokens/s (range, spread) | gain | pairs won | digests |
|---|---|---|---|---|---|
| qwen3-4b-data-processing-cpu16 (bake_mp.py, input rows/s) | 1,725.5 (1,701.0 - 1,838.0, 7.9%) | 2,207.3 (2,165.3 - 2,223.8, 2.7%) | +27.9% | 5/5 | identical (f96a8078..., 7f5baa1d...); 22,199 rows, 90,590,358 tokens |
| qwen3-4b-tokenization-cpu16 | 1,881,143 (1,754,151 - 1,888,947, 7.2%) | 2,401,430 (2,173,420 - 2,420,184, 10.3%) | +27.7% | 5/5 | identical (4ab6a53a..., dfe5bf92...) |
| gemma4-26b-a4b-tokenization-cpu16 | 1,999,247 (1,890,135 - 2,024,233, 6.7%) | 2,875,200 (2,576,339 - 2,888,990, 10.9%) | +43.8% | 5/5 | identical (dae5e449..., 7be37e3c...) |
| gpt-oss-20b-tokenization-cpu16 | 2,236,542 (2,211,306 - 2,249,655, 1.7%) | 2,917,369 (2,884,943 - 2,938,112, 1.8%) | +30.4% | 5/5 | identical (ea1f4b36..., 0e17e099...) |

Gemma's local `content_sha256` (dae5e4493a27859e...) is the one the kit recorded for this row on Modal (attempt 3,
base-1 recording.json): the harness digests what the kit digests. Gemma's gain is the largest at the same settings
(+43.8% against +30.4% and +27.7%), and on Modal its full head measured 1.409x (run 2).

The gpt-oss row above is the rerun on an idle Mac. A first run under another app's load (`FFR_old.app`, 50-65% of a
CPU) gave launches of 66-115 s and spreads of 52% and 29%; its numbers are discarded. In the rerun the first warm-up
launch (discarded anyway) read an older stage_mp.py while ablation branches were checked out in the same tree; the 10
measured launches all hold gpt-oss's 100,674,116 tokens (the row's count) and the kit digests.

Why gpt-oss's base filter looked slow (17.8-30.8 s against Qwen's 11.5 s): contention, not the model. On the same
10,000 documents, single process, the three tokenizers' map output has the same types (`input_ids` int32 lists,
`attention_mask` int8 lists), 10 Arrow chunks each, about the same size (mean row 999 to 1,033 tokens, 9.99 to 10.33 M
tokens) and the same Python filter cost (best of 3: Gemma 3.51 s, gpt-oss 3.41 s, Qwen 3.56 s). On the idle Mac the
gpt-oss base filter took 10.9 s (median of 5). The filter costs per row and per token, and every model's row has the same
100,000 rows and about 100 M tokens.

Where the gain comes from on gpt-oss: the filter (10.9 s to 0.21 s); the map is the same on both sides (33.0 and
33.3 s medians), since its tokenizer pickles in 0.11 s either way and no literal normalizer applies.
