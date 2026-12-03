
Where encode time goes (Gemma 4, 10k documents, one thread, process CPU seconds):
encode_variants.py DIR VARIANT  one fresh process per run; 5 interleaved repeats each, identical ids for all
  stock transformers __call__      11.16 s   1.00x
  stock, backend.encode direct     11.04 s   1.01x   (a) calling the backend directly saves ~1%
  word split                        9.69 s   1.15x
  split, direct                     9.50 s   1.17x
  split + 1M word cache             9.00 s   1.24x   (b) a larger cache saves ~7% more...
  split + cache, direct             8.82 s   1.27x
  split + cache, normalizer replaced by Python str.replace, direct   7.82 s   1.43x
cache.py DIR CAP     ...but BPE does not serialize its cache capacity, so the pickle that ships the
                     tokenizer to datasets.map workers resets it to the default 10,000 (65,536: -6%, +25 MiB/worker)
breakdown.py DIR     a WordLevel model in place of BPE, same pipeline: 7.04 s of 8.88 s, so BPE merging is
                     about 20%; the normalizer about 1.0 s; the split's piece bookkeeping about 3.3 s;
                     the per-text base cost (added tokens, alignments, Encoding) about 2.8 s
pretok.py DIR        splitting in Python and encoding is_pretokenized: 14.2 s against 8.8 s (slower)
full_module.py DIR   the committed install_word_split over all 100k documents: 0 differ
modal_bench.py       the reference row, base vs head, on a CPU-only Modal container from the Halo image

gigatoken_check.py DIR   gigatoken 0.9.0 (Halo's optional backend) on Gemma 4: 0 of 100,000 documents differ
                     from HF; per-row calls on 10k documents, one thread, median of 3 interleaved:
                     HF stock 12.81 CPU-s, HF + split 10.49 (1.22x), gigatoken 0.65 (19.7x); building its encoder
                     takes 0.65-0.73 s. Built from a tokenizer carrying the split it raises "Unsupported
                     pre_tokenizer type for SentencePiece tokenizers: Sequence", so the split is installed only
                     under tokenizer_backend hf. The row's config sets tokenizer_backend: hf.
