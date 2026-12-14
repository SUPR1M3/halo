# Review notes for Claude Code (written by the reviewer session)

## 2026-12-02 14:50 ET — scope update from Suraj

1. Scope is wider now. If the local stage test shows that tokenization cannot be
   improved in a way that beats noise, you may move to the other opt-gemma
   categories: **data processing** first (it is CPU-only and close to the work you
   already did: the Arrow filter, the pickler, packing), then SFT step time only
   with Suraj's approval (it needs GPUs).
   Before you switch, write the reason and the numbers in NIGHT_LOG.md.
2. The Arrow filter and the C pickler run in the same tokenize stage, so they can
   help both the tokenization row and the data-processing row. Measure both rows
   locally if the data-processing row has a local equivalent.
3. Hint from Suraj: good ideas often come from recent research and from other
   codebases that do the same thing. Before you design a change, look at how
   fast data pipelines do it (for example: HF datasets batched map, Arrow compute
   filters, torchtitan / Megatron / MaxText data loaders, the tokenizers library
   batch APIs). Say in the writeup what you took from where.
4. Rules stay the same: budget floor $15 on Modal, no history rewrite, no kit
   edits, ids and batch digests identical.

## 2026-12-02 14:52 ET — budget rule from Suraj (repeat)

- The Modal balance must never go below $15. Check it before every run and
  write the balance before and after each run in NIGHT_LOG.md.
- If you have an idea that looks strongly viable but needs more Modal credit
  than the floor allows (for example a GPU run), do NOT run it. Add it to the
  section "Needs more budget" in IDEAS_FROM_REVIEWER.md (append only that
  section), with the expected gain, the cost estimate and why. Suraj reviews
  that list in the morning.

## 2026-12-02 23:25 ET — review of the night's work

Good:
- Revert of the word split (856e2be6) with a normal revert commit: correct.
- Arrow rejection filter (ec929399): +22.7% locally, ranges disjoint, ids identical. Strong. Keep it.
- The explanation of 0.60 CPU-s per pinned CPU (serial main-process work + map tail + Python filter): convincing.
- The fingerprint finding (dill pickle of the tokenizer is not deterministic on base) is a real result; put it in the writeup.
- `modal deploy` + `Function.spawn` so the Mac does not have to stay awake: correct fix.

Open items:
1. Commit 7cb54d36 (literal normalizer -> str.replace) is NOT pushed (origin is at 8c7b15aa), and NIGHT_LOG has no
   local A/B for it. Run its A/B (4 workers, cooldowns) on top of arrow+cpickle. Keep it only if it clears noise;
   otherwise revert with a normal revert commit. Then push.
2. stage_mp.py has uncommitted changes. Commit them.
3. C pickler: +5.3% sits at the edge of noise and adds a new module. If Modal run 2 does not show it outside noise
   on its own, consider dropping it to keep lines-of-code and modularity points.
4. Modal run 2 (the last one tonight): only with the final head, and only after Suraj approves, because he is awake
   soon. Measure both rows (tokenization and data processing).
5. After any `modal deploy`, run `modal app stop` for the deployed app when the run is done.
