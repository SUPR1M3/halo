# opt-hf: do the Gemma tokenize-stage changes carry over to the Qwen rows? (local only)

All numbers are local: an 8-core Apple M2, 4 map workers, 30 s cooldown before each launch, under `caffeinate`. Each A/B
is 1 discarded warm-up per side plus 5 interleaved pairs (AB, BA, ...), base = stock code, head = the three changes of
`opt/gemma-tokenization` (Arrow rejection filter `ec929399`, C pickler `03c9c0dc`, literal normalizer `7cb54d36`).
Harnesses: [stage_mp.py](../gemma-tokenization/stage_mp.py) (tokenize stage) and
[bake_mp.py](../gemma-tokenization/bake_mp.py) (the data-processing bake). Both compute the kit's own digest
(`digest_rows`, copied verbatim from `scripts/benchmarks/reference/preparation.py`) outside the clock.

## 1. The opt-hf rows

The README maps opt-hf to the `qwen3-*` and `qwen3.5-*` rows. There are 10 (rows.yaml):

| row | category | model | config | tokenizer backend |
|---|---|---|---|---|
| qwen3-4b-tokenization-cpu16 | tokenization | Qwen/Qwen3-4B-Instruct-2507 @ cdbee75f | preparation-fineweb-edu.yaml (preparation_row) | hf |
| qwen3-4b-data-processing-cpu16 | data-processing | Qwen/Qwen3-4B-Instruct-2507 @ cdbee75f | preparation-fineweb-edu.yaml (preparation_row) | hf |
| qwen3-4b-sft-1gpu | step-time | Qwen/Qwen3-4B-Instruct-2507 | qwen3-4b-sft-1gpu.yaml | unset (hf) |
| qwen3-4b-sft-lora-1gpu | step-time | Qwen/Qwen3-4B-Instruct-2507 | qwen3-4b-sft-lora-1gpu.yaml | unset (hf) |
| qwen3-4b-offline-grpo-1gpu | step-time | Qwen/Qwen3-4B-Instruct-2507 | qwen3-4b-offline-grpo-1gpu.yaml | unset (hf) |
| qwen3-8b-sft-fsdp2 | step-time | Qwen/Qwen3-8B | qwen3-8b-sft-fsdp2.yaml | unset (hf) |
| qwen3-8b-sft-cp2 | step-time | Qwen/Qwen3-8B | qwen3-8b-sft-cp2.yaml | unset (hf) |
| qwen3-8b-sft-tp2 | step-time | Qwen/Qwen3-8B | qwen3-8b-sft-tp2.yaml | unset (hf) |
| qwen3.5-9b-kto-fsdp2 | step-time | Qwen/Qwen3.5-9B | qwen3.5-9b-kto-fsdp2.yaml | unset (hf) |
| qwen3.5-35b-a3b-sft-ep8 | step-time | Qwen/Qwen3.5-35B-A3B | qwen3.5-35b-a3b-sft-ep8.yaml | unset (hf) |

The two CPU rows inherit the same `preparation_row` anchor as the Gemma rows: the same config
(`scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml`, `tokenizer_backend: hf`, text mode, packed bfd at
4,096), the same pinned 100,000-row FineWeb-Edu sample and `HALO_DATASET_NUM_PROC=16`. Only the tokenizer differs.
So they run exactly the path of `gemma4-26b-a4b-tokenization-cpu16` and `gemma4-26b-a4b-data-processing-cpu16`. The
eight step-time rows tokenize outside their measured clock; these changes do not reach them.

## 2. Do the three changes apply to Qwen3?

| change | applies to Qwen3-4B-Instruct-2507? | why |
|---|---|---|
| Arrow rejection filter | yes | the same `tokenize_dataset` filter on integer-list `input_ids` |
| C pickler | yes | the map captures the tokenizer; it holds 151,387 merges and 151,643 vocab entries in Python. One measurement: dill 0.86 s, C pickler 0.07 s, 10 MB (Gemma 4: 2.5 s) |
| literal normalizer | no, and it stays off | Qwen3's normalizer is `NFC`, not a literal `Replace`; `resolve_literal_replacements` returns None and nothing changes (every run logs `normalizer_in_python: false`) |

Which tokenizers have a literal-replacement normalizer: of the rows' tokenizers checked so far, only Gemma 4
(`Replace(" ", "▁")`). Qwen3 has `NFC`. Others not checked yet.

## 3. Local A/B: qwen3-4b-tokenization-cpu16 stage

| side | median tokens/s | range | spread | filter s (median) |
|---|---|---|---|---|
| base (stock) | 1,881,143 | 1,754,151 - 1,888,947 | 7.2% | 11.6 |
| head | 2,401,430 | 2,173,420 - 2,420,184 | 10.3% | 0.21 |

+27.7% median; the head won all 5 pairs and the ranges do not overlap. Every run, both sides, 103,997,880 tokens (the
row's count) and the same kit digests: `content_sha256` 4ab6a53af7e4cafc..., batch digests (sha of the list)
dfe5bf925da058a5. Nearly all of the gain is the filter; the map is within 1 s.

## 4. Local A/B: qwen3-4b-data-processing-cpu16 bake

[bake_mp.py](../gemma-tokenization/bake_mp.py): the tokenize stage, Halo's bfd pack over 1000-row batches, save_to_disk
and read back. Both sides wrote 22,199 packed rows and 90,590,358 tokens (the row's counts) with identical kit digests
over `input_ids` and `seq_lengths` (f96a80787a9fa0b9..., 7f5baa1d...) in all 12 launches.

Rerun on an idle Mac (same settings):

| side | median input rows/s | range | spread |
|---|---|---|---|
| base (stock) | 1,725.5 | 1,701.0 - 1,838.0 | 7.9% |
| head | 2,207.3 | 2,165.3 - 2,223.8 | 2.7% |

+27.9% median; the head won all 5 pairs and the ranges do not overlap. Pack and save-and-read take 0.7-0.9 s on
either side; the gain is in the tokenize stage. A first run under another app's load (launches doubled part way,
spreads 82% and 75%) is discarded.

## 5. What is different from Gemma, and could give a new gain

- Qwen3's pre-tokenizer already splits words (a regex `Split` then `ByteLevel`), so its BPE word cache works. Its
  encode time is mostly pre-tokenization: on one thread, 5,000 documents, encode 6.23 s, of which the regex Split
  alone 3.71 s and ByteLevel alone 1.35 s through the Python API (one measurement each; the Python API adds overhead,
  so these are upper bounds). Gemma 4: encode 5.54 s, pre-tokenize 1.47 s.
- The word cache's capacity is not serialized, so each map worker gets the default 10,000 words. tokenizers 0.23.1
  exposes only a private `model._resize_cache`. Not measured yet; fragile if used.
- The literal normalizer does nothing for Qwen3, so the Qwen head is the Arrow filter plus the C pickler.
