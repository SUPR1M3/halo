# Night log: opt-gemma tokenization (2026-12-02/03)

Rules for the night: Modal balance never below $15, at most 2 Modal runs, only for a change with a local stage gain
outside noise (stage_mp.py, 5 interleaved repeats); no kit/rows/config/data edits; no hand-written result block; no
force-push or history rewrite; no large installs; no GPU runs.

## Where things stood at 14:45 ET

- Modal attempt 3 (base db5cca3f vs head a2b214a0, reference row `gemma4-26b-a4b-tokenization-cpu16`, 5 repeats):
  the word split made the stage **slower**: run 1 0.931 (rated within noise), run 2 0.903 (-9.7%, outside noise).
  Run 2 repeats: base 2.87-2.92 M tokens/s, head 2.62-2.71 M. Checks (inputs, batch digests) passed every repeat.
- Modal spend so far: ~$3.75 (attempt 1 $0.001, attempt 2 $1.19, attempt 3 $2.56 incl. a rerun after preemption).

## 14:20 Step 1: local stage A/B, stock vs split (stage_mp.py)

`stage_mp.py DATA stock|split NUM_PROC`: the kit's tokenize clock (tokenizer load + sample load + tokenize_dataset's
map and is_valid_example filter) on the full 100k-row sample, one fresh process per run. Output ids are identical
(sha 521eada2fffda9f8, 103,527,061 tokens, the row's count).

First try, 8 workers, 1 warm-up + 5 interleaved pairs: **unusable**. The Mac throttled: worker CPU for the same work rose
from 283 to ~380 CPU-s across the run, and the per-variant spread was 16-32%. Pairs: split won 3 of 5.

| variant | median tokens/s | range | map s (median) | worker CPU-s (median) |
|---|---|---|---|---|
| stock | 1,647,556 | 1,610,524 - 2,138,644 | 47.7 | 379 |
| split | 1,716,086 | 1,501,256 - 1,781,976 | 46.0 | 372 |

Second try: 4 workers (the M2's 4 performance cores), 25 s cooldown before each run, ABBA order, 6 runs per side.

| pair | stock tokens/s | split tokens/s | stock worker CPU-s | split worker CPU-s |
|---|---|---|---|---|
| 1 (AB) | 1,387,984 | 1,551,103 | 268 | 243 |
| 1 (BA) | 1,163,182 | 1,540,492 | 291 | 241 |
| 2 (AB) | 1,789,760 | 1,891,862 | 208 | 197 |
| 2 (BA) | 1,672,169 | 1,839,377 | 221 | 203 |
| 3 (AB) | 1,679,682 | 1,869,798 | 223 | 195 |
| 3 (BA) | 1,576,117 | 1,786,859 | 232 | 202 |
| median | 1,624,143 | 1,813,118 (+11.6%) | 228 | 203 |

Split wins all 6 pairs and uses less worker CPU in each, but the per-side spread (stock 39%, split 19%) is wider than
the gain, so it is **not outside noise** here; ids identical (sha 521eada2fffda9f8).

**Decision (~14:58): revert the split** (commit 856e2be6, a normal `git revert -n` of afd5a7ee, 09abd23c, 934800fb
and the test part of a2b214a0; analysis scripts kept). Why: the local gain is inside this Mac's noise, so it does not
qualify for a Modal run under tonight's rules, and the only measurement on the scoring platform (Linux x86, 16 pinned
workers) says the split costs 7-10%. A likely reason the two platforms disagree is untested: more, smaller pre-tokens
mean many more small allocations per document, and the allocator and core counts differ. The gigatoken test hang and the
missing pytest footer go away with the test file.

Lesson for every later step: this Mac's stage clock swings 20-40% between runs, so a stage-level gain must be large
(or shown on a sub-step clock like `filter` that it alone changes) to be outside noise here.

## Step 2: why 0.60 CPU-s per pinned CPU (profile and worker timeline)

Modal base-1 (from the launch log timestamps), 35.6 s clock: tokenizer load 1.95 s, sample load 1.31 s, Halo's map
cache key 1.07 s (it parses and re-dumps the 30 MB tokenizer JSON to hash it), **map 26.0 s, filter 5.3 s**.
349 CPU-s / (16 x 35.6 s) = 0.61. With the split (head-1) the map took 29.2 s: the split slowed the map itself there.

Local timeline (stage_mp.py with STAGE_TRACE, stock, 8 workers; map 31.8 s, filter 7.9 s):
- every map worker starts **4.6 s after the map begins**. The main process first pickles the callable once (dill,
  pure Python: 2.5 s for the tokenizer, whose Python `_merges` (514,906 tuples) and `_vocab` (262,144 entries) sit
  beside the Rust backend), datasets hashes that payload for the fingerprint, then the pool starts and each worker
  unpickles it (0.5 s, C unpickler);
- the shards end unevenly: workers sit idle 0.3-2.6 s (mean 1.5 s) at the end of the map;
- the filter is pure Python list building: 7.9 s of 8 busy workers to read one length and one mask per row.
So the 0.60 is serial work inside the clock (loads, cache key, payload pickling: ~7 s on Modal where only one CPU
works) plus the map's tail plus a filter that burns CPU for nothing.

## Step 3a: Arrow rejection filter (commit ec929399)

`filter_rejected_rows` (coordinated_map.py) judges integer-list `input_ids`/`attention_mask` on Arrow batches
(`valid_token_rows`, rejected_rows.py); other columns (GRPO's `prompt`) keep `is_valid_example`. Used by
tokenize_dataset's filter and by coordinated_map_and_filter (SFT/DPO/... runtime tokenization). Source: HF datasets'
own advice to filter with `batched=True` on an Arrow-formatted dataset, and pyarrow.compute's list kernels
(`list_value_length`, `list_flatten`, `list_parent_indices`).

stage_mp.py, 8 workers, 20 s cooldown, 1 warm-up + 5 interleaved pairs (AB/BA alternating):

| variant | median tokens/s | range | spread | filter s (median) |
|---|---|---|---|---|
| stock | 2,530,240 | 2,479,173 - 2,536,583 | 2.3% | 8.20 |
| arrow | 3,105,903 | 3,059,949 - 3,137,232 | 2.5% | 0.23 |

**+22.7%, ranges disjoint: outside noise.** Arrow won all 5 pairs; ids identical (sha 521eada2fffda9f8). Expected on
Modal: filter 5.3 s -> ~0.3 s of 35.6 s, about 1.16x.

## Step 3b: pickler precondition (fingerprint_check.py)

datasets fingerprints the map's output from the dill pickle of the callable. With **stock code** that fingerprint
already differs between two launches on the same sample file (59695d774c9b4c2e vs d519f235eeebb96e, same input
fingerprint ac9fd9beca352ea5): dill's pickle of the tokenizer is not deterministic. And the kit copies the sample into
a fresh directory per launch, which changes the input fingerprint too (c2cdf08d..., 858c31b7...). So "datasets
fingerprints identical" does not hold for base against itself; no pickler can keep what is not there. The C pickle of
the tokenizer gave the same bytes in all 4 launches (4d43e053de1d), so a C-pickled payload makes the fingerprint
stable. Halo's cache key is taken from the bare callable before it is wrapped, so the pickler cannot change it;
batch digests depend on the ids only. Proceeding, with both checked in the tests.

## Modal balance

`modal billing summary` shows spend this cycle but no remaining balance. Correction (16:40): Suraj's credits are
~$200 (from the session notes), not the $30 Starter amount assumed earlier, so the balance is ~$196 after $3.96 spent.

## Reviewer channel

- 14:50 notes read (scope widening, research hint, budget floor). Followed.
- 14:52 note asks to append budget-blocked ideas to IDEAS_FROM_REVIEWER.md. Not followed: Suraj's rule says do not
  edit that file. Such ideas go in "Needs more budget" at the end of this log instead.

## Step 3c: C pickler for map callables (commit 03c9c0dc)

`pickle_map_callable` (map_callable_pickler.py): dill for the callable, the C pickler for each captured object it takes
whole (not builtins/containers/functions/classes/dill helpers, and not when the C pickle names `__main__`). Source:
the idea behind cloudpickle (C pickler plus `reducer_override`, Python 3.8+), done here without a library; Ray's
copy of cloudpickle is in the image but would count as reuse.

stage_mp.py, 8 workers, both sides with the Arrow filter, 1 warm-up + 5 interleaved pairs:

| variant | median tokens/s | range | map s (median) | main-process CPU s |
|---|---|---|---|---|
| arrow | 3,141,164 | 3,060,351 - 3,159,107 | 31.29 | 6.12-6.20 |
| arrow+cpickle | 3,306,507 (+5.3%) | 3,139,877 - 3,336,569 | 29.63 | 3.97-4.03 |

4 wins and 1 tie (pair 5: 3,139,877 vs 3,141,164); the ranges touch only at that pair, so alone it sits at the edge of
noise; its mechanism shows in every run (main CPU -2.2 s, workers start 2.2 s after the map begins instead of 4.6 s).
Ids identical. Note: the module was edited (dill helpers excluded, `__main__` guard) while this A/B ran; the edits
touch only tiny objects, not the tokenizer.

Combined head against stock locally: 2.53 M -> 3.31 M tokens/s (+31%), far outside noise. That is the change the
Modal run measures.

## Modal run 1 of 2 (run_id night1), launched ~15:48

- Before: metered spend this cycle $3.77 (all credits); assumed balance ~$26.2.
- Estimate: ~32 min x $2.0/h = ~$1.1, up to ~$1.5 with a preemption rerun (resumable now) -> balance after >= ~$24.7.
- Job: base db5cca3f vs head 19353641, rows gemma4-26b-a4b-tokenization-cpu16 and gemma4-26b-a4b-data-processing-cpu16,
  5 repeats each; ruff; 6 test files (the 2 new ones, the 2 existing ones that call the changed functions, and the 2
  conventions the new files must meet: file shape and import layering).

### Run 1 failed: cancelled when the Mac thermal-slept (cost $0.21)

- Modal log: `Received a cancellation signal while processing input ... Runner terminated` at 20:54:08 UTC, during
  the first warm-up launch of the tokenization row. status.txt: clone and host passed, nothing else.
- Cause: `pmset -g log`: `15:52:15 Entering Sleep state due to 'Dark Wake Thermal Emergency'` for 924 s. Hours of
  back-to-back 8-worker local A/Bs overheated the Mac; a thermal sleep overrides `caffeinate -i`. Two minutes into
  the sleep Modal cancelled the call: `modal run --detach` keeps the app, but the blocking `.remote()` call from the
  local entrypoint is still tied to the client.
- Spend: metered $3.96 this cycle (+$0.21); assumed balance ~$26.0.
- Fix: the job is now deployed (`modal deploy`) and started with `Function.spawn`, so nothing on the Mac has to stay
  awake. Local A/Bs drop to 4 workers with 30 s cooldowns to keep the Mac cool.
- Decision: the second (last) Modal run of the night waits for the final head (Arrow filter + C pickler, plus the
  normalizer if its local A/B clears noise), so one run measures what would be submitted.

## Step 3d: literal normalizer in Python (commit 7cb54d36)

`literal_normalizer_in_python` (halo/model_loading/literal_normalizer.py): Gemma's normalizer is only
`Replace(" ", "\u2581")`; for text rows under `hf` the bake does it with `str.replace` and encodes with the backend's
normalizer off, then restores it. Refused for any other normalizer, or when an added token holds a pattern or a
replacement (Gemma: 24 added tokens, none). Probe guard raises on any id difference.

First A/B at 8 workers was lost to the Mac sleeping (pmset `sleep 1`, no caffeinate); rerun under `caffeinate -i -s`,
4 workers, 30 s cooldowns, both sides arrow+cpickle, 1 warm-up + 5 interleaved pairs:

| variant | median tokens/s | range | spread | worker CPU s |
|---|---|---|---|---|
| arrow+cpickle | 2,793,317 | 2,789,176 - 2,808,167 | 0.7% | 137.2 |
| +pyreplace | 2,969,794 (+6.3%) | 2,960,277 - 2,981,951 | 0.7% | 127.6 |

**Outside noise; kept.** 5/5 pairs, ids identical on all 100,000 documents (sha 521eada2fffda9f8). 15 of its 17 tests
pass locally (5.5 s); the 2 tokenize_dataset ones need the image.

## Reviewer notes 23:25: read and followed

Pushed 7cb54d36 after its A/B (item 1), committed stage_mp.py (2). Item 3 (drop the C pickler unless Modal shows it
alone): agree to decide after run 2. Run 2 waits for Suraj's approval (4) and the deployed app is stopped after it (5).

## Modal run 2 (run_id night2), approved by Suraj

- Before: metered spend this cycle $3.96 (all credits); balance ~$196 (of ~$200 credits). Floor $15.
- Estimate: ~32 min x ~$2.0/h (32 CPU, 64 GiB) = ~$1.10; at most ~$1.60 with a preemption rerun -> balance after
  >= ~$194.
- Job: deployed + spawned (resumable from status.txt); base db5cca3f vs head cc799a95; rows
  gemma4-26b-a4b-tokenization-cpu16 and gemma4-26b-a4b-data-processing-cpu16, 5 repeats each; ruff; 8 test files.

### Run 2 result (call fc-01M8X4ZHAZBPFPYN0VWM4B3EYP, app ap-1KjkO9WVViBwxIN1JL6dbu, stopped after)

| row | base median | head median | speedup | base range (spread) | head range (spread) | verdict |
|---|---|---|---|---|---|---|
| tokenization (text-tokens/s) | 2,663,353 | 3,751,526 | **1.409** | 2,562,934-2,861,119 (11.2%) | 3,348,340-3,803,068 (12.1%) | outside noise |
| data processing (rows/s) | 2,520.8 | 3,420.0 | **1.357** | 2,429-2,634 (8.1%) | 3,367-3,489 (3.6%) | outside noise |

Both rows: ranges disjoint; checks inputs, batch_digests, cold_launches, whole_launch passed on every repeat; 16 map
workers pinned to CPUs 0-15 (container nproc 32, affinity 48, no cgroup cpu.max, so CPU-seconds by process tree:
tokenization 0.60 -> 0.65, data processing 0.59 -> 0.63 per pinned CPU-second).

Ruff 0.9.10: all checks passed, 2395 files formatted. Tests: arrow_rejection_filter 15/15, literal_normalizer 17/17,
rejection_sentinels 13/13, preprocessing 30 passed 10 skipped, test_conventions 16/16, import_layering 16/16;
map_callable_pickling 17/19 (the 2 multi-rank gloo tests stop on Modal's port range 16000, as in attempt 3: the
sandbox, not the change); map_callable_pickler 5/6: the cross-launch test's subprocess printed a datasets 5 `Column`
with json.dumps (TypeError, a bug in the test script, fixed in the next commit; its remaining assertions are
unverified until the next in-image run).

Cost: $1.20 (billing report for the app); metered this cycle $5.24, balance ~$195. Deployed app stopped; the
data-processing row's baked outputs (360 MB per launch, 4.2 GB) removed from the Volume.

Reviewer item 3 (drop the C pickler unless it shows alone): run 2 measured the three changes together, so it cannot
answer that; locally the pickler alone was +5.3% at the edge of noise. Left in for Suraj to decide.

## Modal balance, read rather than assumed (before the ablation run)

What Modal reports (CLI `modal billing summary --json`; the SDK's `Workspace.billing` has only rates/report/summary,
no balance): this month metered $5.24, credits applied -$5.24, billed $0.00, plan cost $0.00; last month $0. The
remaining credit is shown only on the web dashboard (Settings > Usage & Billing), which this session cannot read.

The two figures in this log were both assumptions: "~$195" = ~$200 credits recalled from an earlier session's notes
minus $5.24; "~$21-25" = the Starter plan's $30/month included credit (plan cost $0 suggests Starter) minus spend.
Neither is read from Modal. Lower bound used for the floor check: $30 - $5.24 = $24.76. Suraj to read the dashboard.

## Modal run 3: pickler ablation (approved by Suraj)

- Base 0043924a (branch ablation/no-pickler: 2131ee75 with 03c9c0dc reverted) vs head 2131ee75; tokenization row only,
  5 repeats; test: tests/cpu/data/test_map_callable_pickler.py (the 2131ee75 fix).
- Estimate: ~17 min x ~$2.0/h = ~$0.60, at most ~$0.90 with a preemption rerun -> balance >= ~$23.9 on the lower
  bound, above the $15 floor.
- Decision rule (Suraj): keep the pickler if its gain is outside noise or if it is needed for the stable fingerprint;
  otherwise revert it.

### Run 3 result: the pickler alone (call fc-01M8X7JFPHTYZPHQE7P6ZTJBYC, app ap-A5L2jTv2lUMa7309dqlyYj, stopped)

| | median text-tokens/s | repeats | spread |
|---|---|---|---|
| base 0043924a (no pickler) | 3,146,225 | 3,276,412 / 2,878,193 / 2,982,912 / 3,146,225 / 3,256,576 | 12.7% |
| head 2131ee75 (pickler) | 3,863,755 | 3,850,313 / 3,594,381 / 3,999,546 / 3,863,755 / 3,916,827 | 10.5% |

**1.228 (+22.8%), outside noise** per compare.py; ranges disjoint (base max 3.28 M < head min 3.59 M). Checks inputs,
batch_digests, cold_launches, whole_launch passed every repeat; CPUs 0-15 pinned. The head saves 6.1 s of clock per
launch (2.2 s on the Mac: dill is slower on this x86 host). Ruff passed. test_map_callable_pickler.py: **6/6** in the
image, including the cross-launch test: the same payload bytes and the same datasets fingerprint under two hash seeds.

**Decision: keep the C pickler** (Suraj's rule: gain outside noise, and it is what makes the fingerprint stable).

Cost: $0.56 (billing report); metered this cycle $5.76; lower-bound balance $30 - $5.76 = $24.24 (dashboard figure
still to be read by Suraj).

## Modal balance from the dashboard (Suraj, 2026-12-03)

Real dashboard balance before run 3: **$24.84**; after run 3 ($0.56): **~$24.28**. Floor $15, so ~$9.28 of headroom.
The "~$200 credits" figure used earlier in this log came from a wrong memory note and is withdrawn; every "~$195"
above should read ~$24.8 at that point. From now on the balance in this log is the dashboard number.

## Modal run 4: final Gemma run, fingerprints, modularity rows, ablations (approved by Suraj, 2026-12-03)

- Balance before (dashboard, Suraj): $24.28. Floor $15.
- Estimate: ~$3.50 (worst ~$4.10 with a preemption rerun) -> balance after ~$20.8 (worst ~$20.2).
- Job: deployed + spawned, resumable, 5 repeats per row, head = opt/gemma-tokenization tip (Halo code identical to
  2131ee75). Runs: gemma4 tokenization and data processing vs db5cca3f; gpt-oss-20b tokenization, qwen3-4b
  tokenization and qwen3-4b data processing vs db5cca3f; gemma4 tokenization vs a19a598e (no Arrow filter) and vs
  008734a6 (no normalizer); the two-launch fingerprint check on base and head; the 8 touched test files; pinned ruff.

### Run 4 result (call fc-01M8XM4CZE7YJEEB9TN04ESH1K, app ap-M5WdtpPqXIVvJjqTilydGp, stopped after)

Head b052d007 (Halo code = 2131ee75), 5 interleaved repeats per side after one warm-up per side, 16 workers pinned
to CPUs 0-15. Checks inputs, batch_digests, cold_launches and whole_launch passed on every repeat of every run.

| label | row | base commit | base median (range, spread) | head median (range, spread) | speedup | compare.py verdict |
|---|---|---|---|---|---|---|
| gemma-tok | gemma4-26b-a4b-tokenization-cpu16 | db5cca3f | 2,842,239 (2,835,452-2,856,072, 0.7%) | 3,886,458 (3,863,133-4,011,913, 3.8%) | 1.367 | outside noise |
| gemma-dp | gemma4-26b-a4b-data-processing-cpu16 | db5cca3f | 2,611.9 (2,532.4-2,656.3, 4.7%) | 3,535.1 (3,472.8-3,631.5, 4.5%) | 1.353 | outside noise |
| gptoss-tok | gpt-oss-20b-tokenization-cpu16 | db5cca3f | 3,192,751 (3,103,354-3,251,059, 4.6%) | 4,023,936 (3,951,840-4,257,114, 7.6%) | 1.260 | outside noise |
| qwen-tok | qwen3-4b-tokenization-cpu16 | db5cca3f | 3,032,376 (2,962,954-3,206,321, 8.0%) | 3,694,228 (3,610,361-3,865,503, 6.9%) | 1.218 | outside noise |
| qwen-dp | qwen3-4b-data-processing-cpu16 | db5cca3f | 2,576.7 (2,549.8-2,660.3, 4.3%) | 3,112.9 (3,084.2-3,454.2, 11.9%) | 1.208 | outside noise |
| abl-no-arrow | gemma4-26b-a4b-tokenization-cpu16 | a19a598e (head without the Arrow filter) | 3,117,661 (2,907,728-3,373,908, 15.0%) | 3,626,168 (3,485,984-4,037,231, 15.2%) | medians +16.3%, rated 1.000 | within noise (margin 17.2%) |
| abl-no-normalizer | gemma4-26b-a4b-tokenization-cpu16 | 008734a6 (head without the normalizer) | 3,905,731 (3,734,073-3,932,060, 5.1%) | 3,922,872 (3,658,755-4,050,082, 10.0%) | medians +0.4%, rated 1.000 | within noise (margin 7.0%) |

Units: text-tokens/s for tokenization rows, input rows/s for data-processing rows.

Fingerprint check (fingerprint_launches.py, two launches, PYTHONHASHSEED 1 and 2, coordinated_map at 2 workers):
base db5cca3f **stable** (019e83e192a6ffd3 both), head **stable** (9147b2fc003e2823 both), ids equal. So on Linux the
base fingerprint does not vary in this check; the instability seen on the Mac (fingerprint_check.py) does not
reproduce here, and the C pickler is not what makes the fingerprint stable on the scoring platform.

Ruff 0.9.10: all checks passed, 2,395 files formatted. Tests: arrow_rejection_filter 15/15, map_callable_pickler 6/6,
rejection_sentinels 13/13, literal_normalizer 17/17, preprocessing 30 passed 10 skipped, test_conventions 16/16,
import_layering 16/16; map_callable_pickling 17/19 (the 2 multi-rank gloo tests stop on Modal's port range 16000,
as in runs 2 and attempt 3).

Cost: $4.04 (billing report for the app); metered this cycle $10.08. Balance: $24.28 - $4.04 = ~$20.24 (dashboard
figure to confirm). Deployed app stopped.

## Modal run 5: usage-map traces on Linux (approved by Suraj)

- Balance before: ~$20.24 (dashboard to confirm). Floor $15.
- Estimate (20% margin): ~$0.48, worst ~$0.60 with a preemption rerun -> balance after >= ~$19.6.
- Job: deployed + spawned, `--traces --rows "" --tests ""`: fetch.py (sample + Gemma 4 tokenizer), then
  competition/analysis/usage-map/trace_stage.py with 16 workers pinned to CPUs 0-15 for stock and for the head
  (Arrow filter + C pickler), one launch each; then py-spy over one kit launch of gemma4-26b-a4b-tokenization-cpu16
  (allowed to fail); pinned ruff.

### Run 5 result (call fc-01M8XXQMM0SKNPMKPKZ3BXKB06, app ap-LrXLOjTTmz3OsDMje8tZyL, stopped after)

Traces for stock and head on Linux, 16 workers pinned: see competition/analysis/usage-map/NOTES.md, section E.
py-spy ran but wrote no file (fell ~20 s behind at 50 Hz). Ruff passed.
Cost: $0.61 (billing report) against an estimate of $0.48 (worst $0.60): one cent over the worst case.
Balance: ~$20.24 - $0.61 = ~$19.63 (dashboard to confirm).

## Idea 1: forked workers inherit the callable (commit dc2fc4ed), local A/B

stage_mp.py, 4 workers, 30 s cooldowns, under caffeinate, 1 warm-up + 5 interleaved pairs, Gemma 4. Base = head
(Arrow filter + C pickler); head = + inherit (held_for_forked_workers):

| variant | median tokens/s | range | spread | worker CPU s (median) |
|---|---|---|---|---|
| arrow+cpickle | 2,698,214 | 2,655,337 - 2,707,116 | 1.9% | 141.1 |
| + inherit | 2,950,675 | 2,945,969 - 2,964,906 | 0.6% | 130.4 |

+9.4%, 5/5 pairs, ranges disjoint; kit digests identical in all 12 launches (dae5e449..., 7be37e3c...); no tokenizers
fork warning on stderr. Linux expectation (run 5 trace): removes 1.1 s of serial task sends and 2.1-2.5 s of unpickle
per worker. Harness note: a by-path module must be in sys.modules, or dill pickles its functions by value with the
module's globals (the first trial without it looked 25% slower).

## Idea 2: map split by text, not rows (commit a79fdf84), local A/B

stage_mp.py, 4 workers, 30 s cooldowns, under caffeinate, 1 warm-up + 5 interleaved pairs, Gemma 4. Base = head +
inherit; head = + balance (64 contiguous ranges of equal characters per worker):

| variant | median tokens/s | range | spread | map s (median) |
|---|---|---|---|---|
| arrow+cpickle+inherit | 2,833,965 | 2,832,844 - 2,849,010 | 0.6% | 34.84 |
| + balance | 2,955,340 | 2,955,139 - 2,959,318 | 0.1% | 33.35 |

+4.3%, ranges disjoint; kit digests identical in all 12 launches. One launch each with tracing: workers end within
0.27-0.67 s of the map's end instead of 0.20-1.94 s. Two harness mistakes on the way, both fixed before the A/B: one
range per worker returned each worker's whole share in one batch (11.5 s of conversion after the last row); and a
stale num_proc=len(ranges) started 256 workers.

## Idea 3: rejected rows dropped inside the map (commit ed56be5a, format fix 8c2d340f), local A/B

stage_mp.py, 4 workers, 30 s cooldowns, under caffeinate, 1 warm-up + 5 interleaved pairs. Base = head + inherit +
balance; head = + fused (keep_rows inside the balanced map, no filter pass):

| variant | median tokens/s | range | spread | filter s |
|---|---|---|---|---|
| ...+balance | 2,967,806 | 2,907,331 - 3,033,716 | 4.3% | 0.21-0.29 |
| ...+balance+fused | 2,978,501 | 2,918,022 - 3,071,920 | 5.2% | 0 |

+0.4%, within noise (ranges overlap); kit digests identical in all 12 launches. On the Mac the head's filter pass is
only 0.2 s; on Linux it took 1.05 s (run 5 trace, one launch), so only a Linux measurement can show this change.

Ablation branches for the final run (one-line changes on top of the head 8c2d340f, made in git worktrees):
ablation/no-inherit 0cdc3826 (no held_for_forked_workers), ablation/no-balance f2fe257b (no balance_by).

## Budget floor lowered (Suraj, 2026-12-03)

Floor $10 (was $15). Balance ~$19.63, so at most ~$9.60 of spend. Official head = ideas 1 + 2 only (Halo code of
a79fdf84); idea 3 is measured as an ablation and kept only if it is outside noise on Linux.

## Modal run 6: official head (ideas 1+2), modularity rows, three ablations (approved by Suraj)

- Branches: head final/ideas-1-2 c9189e62 (tip 26daba5a with ed56be5a and 8c2d340f reverted; Halo code, tests and
  docs byte-identical to a79fdf84); ablation/12-no-inherit 9b7f9809 and ablation/12-no-balance e5e12681 (one-line
  changes on c9189e62); ideas 1+2+3 = opt/gemma-tokenization 26daba5a.
- Runs, 5 repeats each: db5cca3f vs c9189e62 on gemma4 tokenization and data processing, gpt-oss-20b tokenization,
  qwen3-4b tokenization and data processing; on gemma4 tokenization: 9b7f9809 vs c9189e62 (idea 1 alone),
  e5e12681 vs c9189e62 (idea 2 alone), c9189e62 vs 26daba5a (idea 3 on top of 1+2). Fingerprint check on base and
  head, 8 test files on c9189e62 and 4 on 26daba5a, pinned ruff.
- Estimate: ~$4.55, ~$5.45 with the 20% margin, worst ~$6.10 with a preemption rerun. Balance ~$19.63 -> ~$14.2
  (worst ~$13.5), above the $10 floor.

### Run 6 result (call fc-01M8Y66BPJCE7F8X5RQDSRYZ7H, app ap-WSJ5vLYXpmuNM4fNVoixvp, stopped after)

Head = final/ideas-1-2 c9189e62 (ideas 1+2), 5 interleaved repeats per side after one warm-up per side, 16 workers
pinned to CPUs 0-15. Checks inputs, batch_digests, cold_launches and whole_launch passed on every repeat of every
measured run.

| label | row | base | base median (range, spread) | head median (range, spread) | speedup | verdict (margin) |
|---|---|---|---|---|---|---|
| gemma-tok | gemma4-26b-a4b-tokenization-cpu16 | db5cca3f | 2,871,500 (2,812,370-2,903,309, 3.2%) | 5,281,284 (5,243,110-5,352,218, 2.1%) | **1.839** | outside (2.9%) |
| gemma-dp | gemma4-26b-a4b-data-processing-cpu16 | db5cca3f | 2,570.3 (2,501.8-2,636.3, 5.2%) | 4,587.6 (4,325.6-4,604.7, 6.1%) | **1.785** | outside (8.1%) |
| gptoss-tok | gpt-oss-20b-tokenization-cpu16 | db5cca3f | 3,368,074 (3,273,934-3,426,409, 4.5%) | 4,451,824 (4,298,701-4,474,688, 4.0%) | **1.322** | outside (7.5%) |
| qwen-tok | qwen3-4b-tokenization-cpu16 | db5cca3f | 3,233,073 (3,072,242-3,306,701, 7.3%) | 5,386,122 (5,348,616-5,436,977, 1.6%) | **1.666** | outside (3.3%) |
| qwen-dp | qwen3-4b-data-processing-cpu16 | db5cca3f | 2,737.6 (2,657.9-2,869.5, 7.7%) | 4,530.0 (4,467.3-4,754.9, 6.3%) | **1.655** | outside (10.0%) |
| abl-idea1 | gemma4 tokenization | 9b7f9809 (1+2 without inherit) | 4,540,027 (4,442,457-4,594,567, 3.4%) | 5,379,382 (5,316,294-5,527,905, 3.9%) | **1.185** | outside (4.6%) |
| abl-idea2 | gemma4 tokenization | e5e12681 (1+2 without balance) | 4,674,296 (4,381,119-4,826,672, 9.5%) | 5,395,991 (5,289,514-5,636,932, 6.4%) | **1.154** | outside (10.3%) |
| abl-idea3 | gemma4 tokenization | c9189e62 vs head 26daba5a (1+2+3) | - | - | not measured | failed |

Units: text-tokens/s for tokenization rows, input rows/s for data-processing rows.

abl-idea3 failed before its first launch: `RuntimeError: the checkout changed during the run, so the launches that
remain would measure another head` (launching.py verify_head_unchanged), with the traceback in /work/halo. The job
made the 1+2+3 checkout with `git worktree add` from inside the clone just before this run; the tests that ran in
the same worktree afterwards did run there (test_fused_rejection.py exists only at 26daba5a and passed). Fix for any
retry: a separate clone of the bundle at the 1+2+3 commit, and `cd <dir> &&` so a failed cd stops the step.

Fingerprints: base stable (019e83e192a6ffd3 both seeds), head stable (bcd974d74e79d198 both seeds). Ruff 0.9.10: all
checks passed, 2,394 files formatted. Tests on c9189e62: arrow_rejection_filter 15/15, map_callable_pickler 12/12,
balanced_map 10/10, rejection_sentinels 13/13, preprocessing 30 passed 10 skipped, test_conventions 16/16,
import_layering 16/16; map_callable_pickling 17/19 (the 2 multi-rank gloo tests on Modal's port range, as always). On
26daba5a: fused_rejection 11/11, rejection_sentinels 13/13, preprocessing 30 passed 10 skipped; balanced_map 9/10: the
refusal test still expects the message idea 1+2 had, which idea 3 reworded (a test bug on that branch; the refusal
itself raised).

Cost: $3.51 (billing report); metered this cycle $14.15. Balance ~$19.63 - $3.51 = ~$16.12.

## Modal run 7: idea 3 ablation retried (approved by Suraj)

- gemma4-26b-a4b-tokenization-cpu16, 5 repeats: base c9189e62 (1+2) vs head 8cf0431d (1+2+3; Halo code of 26daba5a
  plus the balanced-map test fix), the head measured from a separate clone of the bundle, every cd chained with &&.
- Estimate: ~$0.55, ~$0.66 with the 20% margin, worst ~$0.80. Balance ~$16.12 -> >= ~$15.3, above the $10 floor.
- Rule: outside noise -> propose the two Gemma rows on 1+2+3 (~$1.50); otherwise the submission is final/ideas-1-2.

### Run 7 result: failed again, same error; the real cause found (cost $0.12)

Same `RuntimeError: the checkout changed during the run`, traceback again in /work/halo. Cause (this run and run 6):
the job's command-line parsing for `label=row@base>head` never took the new form (an edit missed a reformatted line),
so the run's base was the literal string `c9189e62>8cf0431d`. In the step's shell command `--base c9189e62>8cf0431d`,
bash read `>8cf0431d` as an output redirection: compare.py ran in /work/halo with base c9189e62 and its output went to
a new file `8cf0431d` inside the checkout, which is exactly the change the kit refuses. The worktree and the cd were
never the problem; the explanation given for run 6 above was wrong.

Fix (not run yet): the parsing is a function, `_parse_run`, tested on the job file itself
(`abl-idea3=...@c9189e62>8cf0431d` -> label, row, base c9189e62, head 8cf0431d), and every value in the compare
command is passed through shlex.quote. Spend: run 7 $0.12; metered this cycle $14.31; balance ~$16.00.

## Modal run 8: idea 3 ablation, with a preflight (approved by Suraj)

- Preflight in the job, before any compare: prints each run's (label, row, base, head) and checkout, and raises if a
  head checkout is not at its expected commit or `git status --porcelain` is not empty. Run locally on a clone of a
  local bundle: gemma-tok -> main checkout c9189e62, clean; abl-idea3 -> base c9189e62, head 8cf0431d in its own
  clone, HEAD 8cf0431daeed, clean; a checkout moved to another commit raised; a stray file named 8cf0431d (what runs 6
  and 7 wrote) raised.
- gemma4-26b-a4b-tokenization-cpu16, 5 repeats: c9189e62 (1+2) vs 8cf0431d (1+2+3). Estimate ~$0.55, ~$0.66 with the
  margin, worst ~$0.80; balance ~$16.00 -> >= ~$15.2, above the $10 floor.

### Run 8 result (call fc-01M8YESHWFFF357GZFCN8D62EF, app ap-C0Nierexo4MvWHljbc2NwW, stopped after)

Preflight on Linux: `abl-idea3 base=c9189e62 head=8cf0431d dir=/work/at-8cf0431d HEAD=8cf0431daeed clean=True`.

gemma4-26b-a4b-tokenization-cpu16, 5 repeats per side: base c9189e62 (ideas 1+2) 5,191,373 text-tokens/s median
(5,323,160 / 5,174,015 / 5,257,081 / 5,191,373 / 4,899,839, spread 8.2%); head 8cf0431d (1+2+3) 5,481,664
(5,568,001 / 5,377,690 / 5,650,351 / 5,384,306 / 5,481,664, spread 5.0%). Medians +5.6%, the head saves 1.1 s of
clock per launch, but compare.py rates the point **within noise** (margin 7.3%, set by the base's 8.2% spread) and
counts it as 1.000. Checks inputs, batch_digests, cold_launches, whole_launch passed on every repeat.

Decision by Suraj's rule: within noise -> the submission branch is final/ideas-1-2 (idea 3 reverted there).
Cost: $0.43 (billing report). Balance ~$16.00 - $0.43 = ~$15.57.

## 2026-12-05: last round (A, A+3, P1), after a Mac hang

The Mac hung during the previous session's multi-process work (an 8-process saturation test, then datasets maps at
num_proc=2) and Cursor was force-quit. No process from it survived. Its uncommitted batched-encode code is WIP commit
deddf815 on opt/batched-encode.

Rules from Suraj, from now on:
- No multi-process code on the Mac: no stage_mp.py with num_proc > 1, no local test that forks or starts a pool.
  Local work is single-process correctness checks (num_proc=1) on a 10k-row slice, lint and the link check only. Every
  speed A/B and every test with workers runs on Modal.
- Budget: balance ~$15.57, floor $5. ~$4 stays reserved for the final official run (all 5 rows). Up to ~$6.50 for
  tests: 5-repeat screening first, 10 repeats only for a promising change. Suraj approves every run.

What the interrupted session measured (single process unless noted, 2,500 Gemma docs, ids sha identical in every
variant): per-text HF call 5.6 CPU-s, backend encode 5.5, encode_batch 5.5, encode_batch_fast 4.3 (-23%). 8
concurrent processes (the run that preceded the hang, not repeated): CPU sum HF 35.4 / 42.0 vs encode_batch_fast
30.2 / 28.1 over two reps. A datasets batched map that returns fewer rows than it gets, including none for a whole
batch, kept its features at num_proc=1 and 2; a split that loses every row comes back with the source's columns.

### A and A+3 (local, single process only)

- A, `ea2bc812` (opt/batched-encode): `build_text_batch_processor` encodes each batch with one `encode_batch_fast`
  call after resetting the truncation and special-token state `tokenizer(...)` resets; a tokenizer whose call path a
  class replaces is called per text. `coordinated_map`'s balanced path hands a batched map each range as one batch.
- A+3, `5637c0dc` (opt/batched-encode-fused, on A): the batched map leaves out the rows `is_valid_example` drops (no
  text, or no ids), so the text-mode bake runs no filter pass; `_reject_lost_split` keeps the report and the refusal.
- 10k sample rows, Gemma 4 / Qwen3 / gpt-oss, max_length 4096 and 64, truncated and not, with empty, None, blank,
  non-string and special-token rows planted: A's ids equal the per-row map's in all 9 cases; A+3's kept rows equal the
  per-row map plus `is_valid_example` (9,997 of 10,000) in all 9.
- New `tests/cpu/data/test_batched_text_encode.py`: 8 single-process cases pass; mutations (no truncation reset, no
  special-token reset, predicate always true, EOS slot not reserved, A+3's drop removed) each fail one. Its
  `tokenize_dataset` cases, the balanced-map batched cases and every test with workers are for Modal. Ruff 0.9.10
  clean; link check clean.
- No speed number locally, by the rule above.

### P1: workers read their own part of the sample (feasibility, no code)

Not feasible as posed. The kit's sample (`sample/10BT/000_00000.parquet`, its sha checked every launch) has one row
group: 100,000 rows, 483 MB of Snappy text in one column chunk. A worker cannot read a row range of it without
decoding the whole chunk, so 16 workers would each decode all of it (16x the CPU, no less clock). Where it happens:
`measure_tokenization` calls `load_input_dataset` -> `load_dataset_from_source` -> `load_dataset("parquet",
data_files=...)`, which converts the file to an Arrow cache in the main process inside the clock (cold cache every
launch), then forks map workers that memory-map it. Measured on Linux: sample load 1.31 s of the 35.6 s base clock
(Modal base-1); about 1.3 s is the ceiling of any P1 variant, ~6.7% of the head's ~19.6 s clock. A variant that
would work, keeping the Arrow table in memory and skipping the cache write, changes the loader every method uses (RAM
for large corpora, the fingerprint of an in-memory table) for at most part of 1.3 s. Recommendation: drop P1.

P1 dropped by Suraj (2026-12-05): the kit's sample is one row group (its file sha 6c28be092469c33d, the same file
checked here), so workers cannot read their own part; the most any variant saves is the 1.31 s sample load.

## Modal run 9: screening A and A+3 (approved by Suraj)

- gemma4-26b-a4b-tokenization-cpu16, 5 repeats per side: point A = base c9189e62 (submission, ideas 1+2) vs head
  ea2bc812 (A); point A3 = base ea2bc812 vs head 5637c0dc (A+3). No data-processing point. If A passes, the
  10-repeat run covers both Gemma rows, after Suraj approves it.
- Before any launch: preflight (each head at its commit, clean), then on each head ruff (--no-cache) and all of
  tests/cpu/data through test_gate.py (xdist -n8 if present). Modal's ephemeral ports start at 16000, below
  tests/common/ports.py's pool floor of 20000, so the job first tries `sysctl -w` and otherwise loads a pytest plugin
  from /tmp that reports a floor of 32768; ports.log and the report say which one held. A gloo test failing on an
  address already in use is retried once; any other failure, or a second one, fails the gate and that head is not
  timed.
- thread_probe.py at ea2bc812: inside a forked map worker of tokenize_dataset (4 workers, 40k rows), the worker's
  TOKENIZERS_PARALLELISM and the threads that spend CPU while encode_batch_fast runs; a control process with
  TOKENIZERS_PARALLELISM=true shows what a multi-threaded encode looks like to the probe.
- Estimate: 2 points ~$0.90, the two test gates and the probe ~$0.65 (all of tests/cpu/data, not timed before on
  Modal), setup ~$0.10: ~$1.65, ~$2.00 with the 20% margin, worst ~$2.60 with a preemption rerun (steps resume).
  Balance ~$15.57 -> >= ~$13.0; floor $5 and the ~$4 final-run reserve untouched.

### Run 9 result: A and A+3 both outside noise (cost $3.23, over the worst-case estimate)

- Port fix: **sysctl** (16000-65535 -> 32768-60999; ports.log). The /tmp plugin was not used, and no test was retried.
- Preflight: ea2bc812 and 5637c0dc each at its commit, clean.
- Gates, ruff 0.9.10 plus all of tests/cpu/data with xdist -n8: ea2bc812 1,766 passed, 294 skipped, 0 failed
  (35 min 24 s); 5637c0dc 1,771 passed, 294 skipped, 0 failed (33 min 25 s). Both GATE PASS.
- Thread probe (ea2bc812, 4 forked workers, 40k rows): every worker sees TOKENIZERS_PARALLELISM=false (the parent
  too), runs 1 thread, and encode_batch_fast's first batch (141-197 docs) takes 0.27 s wall at 0.27 s CPU (CPU/wall
  0.99-1.00). Control with TOKENIZERS_PARALLELISM=true on 400 docs: 49 threads with CPU, CPU/wall 26.3. So the batched
  encode stays single-threaded inside a worker; A's gain does not come from Rust threads oversubscribing the 16 CPUs.

| point | base -> head | base median text-tokens/s | head median | gain | noise margin | kit checks | clock saved |
|---|---|---|---|---|---|---|---|
| A | c9189e62 -> ea2bc812 | 5,335,138 | 5,961,129 | **+11.7%** | 1.75% | outside noise; inputs, batch_digests, cold_launches, whole_launch ok | 2.0 s |
| A3 | ea2bc812 -> 5637c0dc | 6,020,811 | 6,458,478 | **+7.3%** | 2.96% | outside noise; all 4 checks ok | 1.2 s |

The slowest head repeat beats the fastest base repeat at both points (A: 5.89M vs 5.36M; A3: 6.37M vs 6.05M).
Together, c9189e62 -> 5637c0dc is about +19.9% on the tokenization row at 5 repeats (the product, not a measured
point). Both changes stay under the decision rule, pending the 10-repeat run on both Gemma rows.

Cost: $3.23 (billing report, app ap-fIeFNBjbbL; the last hour's bucket may add a few cents). Estimate was ~$2.00,
worst ~$2.60. Cause of the overrun: the two full tests/cpu/data gates took ~69 min of the ~100 min container time
(~$2.25), against the ~$0.65 assumed; the timed points cost ~$0.37 each, as expected. Balance ~$15.57 - $3.23 =
**~$12.34**. Floor $5 and the ~$4 final-run reserve leave ~$3.34; test budget left ~$3.27 of $6.50.

### Rule from Suraj after run 9: a scoped test gate, and test time in every estimate

Run 9's real cost is $3.23 against an estimate of ~$2.00 (worst ~$2.60): the full tests/cpu/data gate took 35 min
24 s on ea2bc812 and 33 min 25 s on 5637c0dc, ~$2.25 of the run. From run 10 on:
- The gate runs only the test files the change touches, plus the gloo tests for coordinated_map. test_gate.py takes
  them as one comma-separated list (still: one retry of a gloo test on an address in use, nothing else retried).
- For the A/A+3 change (c9189e62..5637c0dc) that list is: touched, test_balanced_map, test_batched_text_encode,
  test_map_callable_pickler, test_rejection_sentinels; coordinated_map's gloo tests (files calling both
  run_gloo_ranks and coordinated_map), test_coordinated_op_not_main_first, test_coordinated_operation_failure,
  test_map_callable_pickling, test_multinode_dataset_loading.
- Every estimate states the gate's time and cost. From run 9's JUnit, those 8 files hold ~2,000 s of test time per
  head (measured under the full suite's -n8 load, so likely high), longest test 135 s: ~5-7 min per head with -n8,
  ~$0.17-0.23 per head at run 9's ~$0.032 per container-minute.

## 2026-12-05: after run 9 (Suraj): no run 10, B dropped, C examined

- Run 10 (the 10-repeat run) is not started: the final official run (db5cca3f vs the final head, all 5 rows) replaces
  it. Code changes end on Dec 6; if C is within noise, the final head is A+3 (5637c0dc). submission/opt-gemma is not
  touched until Suraj says so.
- Balance: the dashboard figure is pending from Suraj; until then ~$12.34 (computed: ~$15.57 - run 9's $3.23).
- **B dropped.** It overlaps the tokenizer and sample loads on the data-processing row only (the tokenization row's
  order is kit code), for an expected 0.4-1.0 s (at most the 1.31 s sample load), ~2-5% of that row: likely within
  noise, and it measures nothing on the tokenization row.

### C, measured locally (Mac, one process, Gemma/Qwen/gpt-oss tokenizers)

- On the A+3 head the content signature is computed **once** per launch, not twice: the balanced path names the plain
  map (process_batch's closure holds the tokenizer); the ranges' map is keyed by a partial whose `fn=` keyword
  `kwargs_fingerprint` sees only as a function's type name, and a partial has no closure. So option 1 (memoize)
  saves nothing.
- Gemma's signature, best of 3: to_str 0.11 s, json.loads 0.19 s, json.dumps(sort_keys) 0.29 s, md5 0.03 s, total
  0.62 s (Qwen 0.24 s, gpt-oss 0.47 s). Most of the dumps is the sort of the 262,144-entry vocab dict.
- Hashing the raw `to_str()` from `"added_tokens"` on (no parse, no sort) is **not deterministic**: across 6 fresh
  processes (run one after another) the roster's three digests held, but a WordLevel backend with a 40-token template
  and 60 added tokens gave 6 different digests. The sort in today's code is load-bearing; this option is rejected.
- Same key value, stdlib only: `check_circular=False` saves 0.04 s of 0.62 s. Noise.
- orjson (loads, then dumps with OPT_SORT_KEYS): Gemma 0.58 -> 0.32 s, Qwen 0.21 -> 0.11 s, gpt-oss 0.46 -> 0.26 s.
  Scaled to Linux (1.07 s on stock), ~0.45-0.5 s saved, ~3% of the A+3 head's ~16 s clock: at the edge of run 9's
  noise margins (1.75% and 2.96%). It needs orjson as a direct dependency in pyproject.toml and uv.lock, both
  sensitive paths (orjson 3.11.9 is already in the image, through gradio, so no rebuild), and it re-keys every
  cached map once, for every user.
- Branch opt/cache-key made at 5637c0dc; no code on it yet. Waiting for Suraj's decision on the pyproject pin.
- **C dropped (Suraj).** AGENTS.md: "It installs nothing. A change to pyproject.toml or uv.lock is not installed for
  the rerun." A direct orjson pin would not reach the official rerun, and code may not depend on a transitive package
  (orjson through gradio) either. The stdlib levers are noise (above). opt/cache-key stays at 5637c0dc, unused.
- **The final head is A+3.** final/ideas-1-2 fast-forwarded to 07ccde01 (Halo code identical to 5637c0dc; the commits
  after it touch competition/ only). The writeup and SUBMISSION.md are updated next, result numbers TO BE FILLED.

## Final official run (approved by Suraj)

- Dashboard balance before it: **$12.29** (Suraj; the computed ~$12.34 was $0.05 high).
- Base db5cca3f vs head 26185306 (final/ideas-1-2; Halo code = 5637c0dc, A+3), 5 repeats, all 5 rows:
  gemma4-26b-a4b-tokenization-cpu16, gemma4-26b-a4b-data-processing-cpu16, gpt-oss-20b-tokenization-cpu16,
  qwen3-4b-tokenization-cpu16, qwen3-4b-data-processing-cpu16.
- Gate on 26185306 before any launch, `-m cpu`: ruff, the 6 touched test files (test_arrow_rejection_filter,
  test_balanced_map, test_batched_text_encode, test_map_callable_pickler, test_map_callable_pickling,
  test_rejection_sentinels), the 3 coordinated_map gloo files (test_coordinated_op_not_main_first,
  test_coordinated_operation_failure, test_multinode_dataset_loading) and tests/cpu/conventions. Any failure: no timing.
- Estimate: setup and ruff ~3 min ~$0.10; gate ~6-7 min ~$0.22 for the 9 files (from run 9's JUnit) plus the
  conventions folder, not timed on Modal (likely a few minutes, ~$0.10); 5 rows ~55-65 min ~$1.75-2.10. ~$2.35, ~$2.80
  with the 20% margin, worst ~$3.30. Balance $12.29 -> >= ~$9.0, above the $5 floor.

### Final run, attempt 1: stopped at the gate (cost $0.50), nothing timed

Call fc-01M932ZTHC2NS1ST1KJBASKXAZ, app ap-J1YIwSYOXQ, stopped after. Preflight clean; port fix sysctl; ruff passed.
Gate on 26185306 (`-m cpu`, xdist -n8, 13 min 46 s): 874 passed, 4 skipped, 7 failed, no retry (none was an address in
use). Every failure is in tests/cpu/conventions; none of those files, nor what they import (tests/common/gloo, memory,
repo, ep_reference, tiny_models, halo.distributed.expert_parallel), changed between db5cca3f and the head, which
touches only halo/data/pipeline, halo/data/preprocessed/tokenization.py and six tests/cpu/data files:
- test_gloo_harness, 4 cases `test_each_rank_starts_with_torchrun_omp_threads...`: `{'before': 32, 'after': 32,
  'omp': '1'} != {'before': 1, 'after': 1, 'omp': '1'}` (and the same with omp '3'): the ranks see 32 torch threads
  whatever OMP_NUM_THREADS says, in this container.
- test_gloo_harness `test_ranks_waiting_on_a_peer_that_polls_without_end_are_killed_at_the_stall_bound`: `RuntimeError:
  ... Timed out waiting 30000ms for recv operation to complete` (a timing bound, under -n8 load).
- test_host_peak_rss: `FileNotFoundError: [Errno 2] No such file or directory: '/proc/self/clear_refs'`: Modal's
  sandbox kernel has no clear_refs.
- test_ep_grad_scoring `[gpt_oss]`: `assert tensor(0.9999) > 0.9999` on `model.layers.0.self_attn.k_proj.bias`: a
  cosine bound met to 4 places on this CPU.
Likely environment failures that the base would show too; not yet run on the base on Modal. Balance $12.29 - $0.50 =
**$11.79** (the later billing report puts attempt 1 at $0.53: see attempt 2's result). The conventions folder took ~14 min, not the "few minutes" estimated; the gate cost ~$0.45.

### Final run, attempt 2 (Suraj's gate rule for the 7)

- Same timing as approved: base db5cca3f vs head 26185306, 5 rows, 5 repeats.
- Gate on the head: ruff, the 6 touched test files and the 3 coordinated_map gloo files (`-m cpu`, xdist -n8). The
  conventions folder is not run again: in attempt 1 it passed on this head except the 7.
- The 7 run serially (no -n), same flags, on the base checkout and on the head checkout, each importing its own Halo
  (paired_gate.py). A test of the 7 may fail on the head only if it fails on the base with the same error type (the
  exception class; pytest's bare-assert message counts as AssertionError). Any other head failure stops the run.
  Checked locally on synthetic tests: a shared failure passes; a head-only failure, a changed error type or a node id
  missing on the head stops it. The 7 are not reported as passed.
- Estimate: the 7 took 79 s in all in attempt 1, so ~4 min for both sides with imports (~$0.13); the 9 gate files
  ~6-7 min (~$0.22); setup ~$0.10; 5 rows ~$1.75-2.10. ~$2.35, ~$2.80 with the margin, worst ~$3.30. Balance $11.79 ->
  >= ~$8.5.

### Final run, attempt 2: result (cost $2.00)

Call fc-01M934D9RQXTBRW44DE8A8347S, app ap-uqJrcyW3nn, stopped after; downloaded from the volume's /final2. Preflight
clean; port fix sysctl.

- Ruff 0.9.10 on 26185306: all checks passed.
- Gate on 26185306, the 9 files (`-m cpu`, xdist -n8, 5 min 44 s): 115 passed, 0 failed, 0 skipped, no retry.
- The 7, serially, same flags (72.5 s on the head). Not passed: 6 fail on both sides with the same error type, 1
  passes on both:

| test | base | head | gate |
|---|---|---|---|
| test_gloo_harness `...torchrun_omp_threads...[torchrun_default-one_rank]` | fail AssertionError | fail AssertionError | allowed |
| test_gloo_harness `...[torchrun_default-two_ranks]` | fail AssertionError | fail AssertionError | allowed |
| test_gloo_harness `...[caller_export-one_rank]` | fail AssertionError | fail AssertionError | allowed |
| test_gloo_harness `...[caller_export-two_ranks]` | fail AssertionError | fail AssertionError | allowed |
| test_gloo_harness `..._killed_at_the_stall_bound` | fail ProcessRaisedException | fail ProcessRaisedException | allowed |
| test_host_peak_rss `test_the_peak_follows_an_allocation_and_restarts_on_a_reset` | fail AssertionError | fail AssertionError | allowed |
| test_ep_grad_scoring `test_routing_pinned_on_its_own_picks_changes_nothing[gpt_oss]` | passed | passed | ok |

  Errors, identical on both sides: the 4 thread cases see `{'before': 32, 'after': 32, 'omp': '1'}` (or '3') where
  the test expects OMP_NUM_THREADS; the stall-bound test's rank 0 raises `RuntimeError: ... Timed out waiting 30000ms
  for recv operation to complete` (so the 30 s timeout fails serially too, not only under -n8 load); the peak-RSS
  probe dies on `FileNotFoundError: ... '/proc/self/clear_refs'`, which the test reports as an AssertionError. The
  ep_grad_scoring cosine bound passes serially on both sides: attempt 1's failure came under the -n8 load. PAIRED PASS.
- Timing, base db5cca3f vs head 26185306, 5 interleaved repeats per side, all kit checks (inputs, batch_digests,
  cold_launches, whole_launch) passed on every repeat:

| row | base median (spread) | head median (spread) | gain | noise margin | verdict |
|---|---|---|---|---|---|
| gemma4-26b-a4b-tokenization-cpu16 (text-tokens/s) | 3,754,420 (3.6%) | 8,057,547 (3.1%) | 2.146 | 4.67% | outside noise |
| gemma4-26b-a4b-data-processing-cpu16 (rows/s) | 3,510.0 (2.5%) | 6,913.2 (3.8%) | 1.970 | 4.51% | outside noise |
| gpt-oss-20b-tokenization-cpu16 (text-tokens/s) | 4,785,688 (4.2%) | 7,740,853 (8.0%) | 1.618 | 9.41% | outside noise |
| qwen3-4b-tokenization-cpu16 (text-tokens/s) | 4,187,726 (2.9%) | 8,350,330 (3.5%) | 1.994 | 4.29% | outside noise |
| qwen3-4b-data-processing-cpu16 (rows/s) | 3,806.6 (2.3%) | 7,187.0 (5.0%) | 1.888 | 7.23% | outside noise |

- The base here is faster than run 6's base on the same commit (3,754,420 against 2,871,500 text-tokens/s on the
  Gemma tokenization row): a different container. Only same-job ratios are compared.
- Copied with fill_result.py: results/final/<row>/result.json and report.txt for the 5 rows; the manifest's result
  block is the gemma-tok report's, verbatim with `seed: null`, artifacts the 5 result.json. Manifest run.command,
  config, minutes (0.7: the head's cold warm-up launch, 39.8 s), dataset and subset filled from the kit output.
- Cost from Modal's billing report: attempt 2 $2.00 ($0.12 + $1.87), inside the $2.35 estimate; attempt 1 $0.53
  (the report now shows $0.53, not $0.50). Balance $12.29 - $0.53 - $2.00 = **$9.76**. Modal spend in all: $20.21.
- submission/opt-gemma not rebuilt (waiting for Suraj).

## 2026-12-05: the serial part of the tokenization clock, profiled on the Mac (Suraj): stop

Steps 1-2 of the gemma4-26b-a4b-tokenization-cpu16 clock, before any worker starts, at Halo code identical to
26185306. No code change, no Modal, no workers: one process per repeat on the Mac, TOKENIZERS_PARALLELISM=false, a fresh
HF_DATASETS_CACHE each time, the row's config and its 100,000-row sample (sha256 6c28be09). As in the kit, the library
imports, CLI logging and the page-cache reads of the tokenizer files and the sample come before the clock. Halo needs
torch to import and the Mac venv has none, so the harness (scratchpad only, not committed) loads Halo's own
map_cache_key, text_rows and coordinated_map from their files, with the torch-bound rank and collective helpers stubbed
(none is called by what is timed), and runs verbatim copies of load_tokenizer's body and load_dataset_from_source's local
branch with this config's values. The kit's tokenizer hash matches Linux (bca34862). 3 repeats per part, medians.

| part | Mac time | library Rust/C | library Python | Halo code | disk I/O |
|---|---|---|---|---|---|
| 1. load_tokenizer, Gemma 4 | 0.844 s | json C decoder: tokenizer.json (32 MB) parsed in Python twice, 0.24 s each; Rust BPE built from Python vocab and merges ~0.16 s | convert_to_native_format's vocab dict and merge tuples 0.14 s; class lookup 0.002 s; imports 0.015 s | none | warm reads |
| from_pretrained | 0.826 s | (above) | (above) | | |
| apply_tokenizer_overrides | <0.0001 s | | | pad = eos | |
| the 3 log lines | 0.018 s | len() 0.017 s | | f-strings | |
| 2. load_input_dataset | 0.60-0.71 s (0.92-1.14 s in two later runs; CPU 0.45-0.49 s) | Parquet read and decompress 0.31-0.33 s; Arrow copy write 0.12-0.26 s | builder setup, as_dataset ~0.1 s CPU | none | writes 487,927,491 B |
| 3. _tokenizer_content_sig, Gemma 4 | 0.599 s | to_str ~0.1 s; json.loads 0.15 s; json.dumps(sort_keys) 0.26 s | | the function | none |
| map_cache_file_name, the plain map | 0.600 s | the sig, len() 0.02 s | | getsource 0.001 s | none |
| _text_balanced_ranges + the ranges map's name | 0.083 s + 0.0005 s | Arrow utf8_length | | numpy cumsum, searchsorted | none |

Other tokenizers: load_tokenizer Qwen3 0.192 s, gpt-oss 0.329 s; content sig Qwen3 0.220 s, gpt-oss 0.463 s.

Findings:
- Gemma's tokenizer load is transformers 5.24.1's code. GemmaTokenizer and Qwen2Tokenizer define their own __init__, so
  convert_to_native_format (tokenization_utils_tokenizers.py:124) parses tokenizer.json in Python and rebuilds the
  backend from Python objects; gpt-oss's generic class reads it in Rust (Tokenizer.from_file 0.30 s). Gemma's
  tokenizer_config.json has no added_tokens_decoder, so the legacy path (tokenization_utils_base.py:1947) parses the
  whole tokenizer.json once more just for added_tokens. The Rust parse alone (from_file): Gemma 0.37 s, Qwen3 0.13 s,
  gpt-oss 0.30 s.
- len(tokenizer) is 0.009-0.017 s and is backend.get_vocab_size(with_added_tokens=True) itself
  (tokenization_utils_tokenizers.py:768): same values (Gemma 262,144, Qwen3 151,669, gpt-oss 200,019), same time.
- datasets' Parquet builder writes a full Arrow copy: one parquet-train.arrow of 487,926,968 B per launch, since the
  kit's cache is new each launch. Read and decompress 0.31-0.33 s; the copy's write 0.12-0.26 s; wall time above CPU
  time is the Mac's disk writeback.
- One thread, and Arrow cannot use more: the sample is one row group whose text column is one 284 MB Snappy chunk;
  pq.read_table takes 0.30 s with threads and 0.27-0.29 s without, CPU equals wall. datasets also sets
  batch_readahead=0. The file's layout is the kit's.
- Linux scale: the usage-map notes give 1.41 (loads, 3.38 s Linux against 2.40 s Mac, the Mac figure with cold
  imports); today's data give ~2.0 (head load_s 3.05 s Gemma, 2.1 s gpt-oss, 1.6 s Qwen3 in the final run, against
  1.49 s on the Mac). The loads are ~24% of the head's 12.85 s Gemma clock on Linux.

What Halo could change, and the checks (identical output: rows, ids, the kit's tokenizer hash, the map's cache name;
nothing moved out of the clock; no new dependency; large datasets, other models and trust_remote_code; no needed log
line removed):

| candidate | Linux saving | fails |
|---|---|---|
| pass added_tokens_decoder so Gemma's second parse is skipped | 0.34-0.49 s, Gemma only | other models and trust_remote_code (relies on transformers' legacy path, model-specific); identical state unproven (init_kwargs differ) |
| load through the generic class (Rust from_file) | ~0.6-0.9 s, Gemma | the cache name (the class name is in the key); the model's own class behavior; trust_remote_code |
| keep the sample in memory, no Arrow copy | 0.35-0.7 s, every row | large datasets (RAM); the cache name (no cache file: the key falls back to the random _fingerprint, split across ranks) |
| more Arrow threads for the read | none | one column chunk |
| cheaper cache key (orjson; raw to_str) | ~0.4 s | new dependency; raw to_str is not deterministic |
| drop the vocab-size log line | ~0.03 s | a log line users read |

Saving that passes every check: 0 s, under the ~0.6 s noise margin (4.67% of ~12.7 s). Stop: no change to the serial
part. Its cost is in transformers and datasets.

## 2026-12-05: idea D, the tokenizer content hash in a background thread (Suraj): stop at stage 1

Branch opt/prefetch-sig made at 26185306; no Halo code on it (this section first went there, as 1970a3a1). Stage 1
only, on the Mac: one process, one extra thread, TOKENIZERS_PARALLELISM=false, the Gemma 4 tokenization row's
tokenizer and sample, Halo's own `_tokenizer_content_sig` from 26185306, a fresh process and HF_DATASETS_CACHE per
repeat, serial and background runs interleaved.

| repeat | a) load, then sig (s) | b) sig in a thread during the load (s) | saving (s) |
|---|---|---|---|
| 1 | 1.175 | 1.113 | 0.063 |
| 2 | 1.200 | 1.235 | -0.034 |
| 3 | 1.130 | 1.118 | 0.012 |
| median | 1.175 | 1.118 | 0.057 (paired mean 0.014) |

- In a), the load takes 0.54-0.58 s and the hash 0.57-0.60 s. In b), the thread still takes 0.57-0.60 s, but the load
  now takes 1.11-1.23 s: it waits for the thread.
- CPU time is the same in both (a: 1.03-1.07 s, b: 1.02-1.04 s), about 0.9 CPU-seconds per wall second. Nothing runs
  in parallel. `json.loads` and `json.dumps(sort_keys=True)` hold the GIL for most of the hash, and the load's
  datasets builder is Python that needs the GIL too. Only `to_str` (0.11 s) and Arrow's decompress release it.
- `backend.to_str()` on the unchanged tokenizer: 10 calls, identical strings (11,253,965 characters), 0.106-0.113 s
  each. So the stale-key guard would work, but it costs one more `to_str` at use time, 0.11 s on the Mac, which is
  more than the overlap saves.
- Scaled to Linux (x1.41): at most ~0.08 s saved, minus ~0.15 s for the guard. The net is zero or negative, against a
  noise margin of ~0.6 s (4.67% of the ~12.7 s clock).
- **Under the 0.3 s bar: stop, no stage 2, no stage 3, no Modal run. D dropped (Suraj).** opt/prefetch-sig stays at
  26185306 plus this log entry. A thread could only help if the hash released the GIL (a C JSON library, which is a
  new dependency) or ran in another process (which moves work around, and is multi-process).

## 2026-12-06: idea E, the text map returns Arrow, not Python lists (Suraj): stop at stage 1

Branch opt/arrow-output made at 26185306, local only; no Halo code on it. Stage 1 on the Mac, one process,
TOKENIZERS_PARALLELISM=false, Halo's code from 26185306. The input is one worker's share of the Gemma 4 tokenization
row: the first 64 of the 16 x 64 balanced ranges, rows 0-6186. It is mapped as that worker maps it, with `ranges.map`
at batch_size=1 and `_map_ranges` over `build_text_batch_processor` (truncate=False), into a fresh cache file. Fresh
process and HF_DATASETS_CACHE per repeat, the three variants interleaved, 3 repeats.

- today: `process_batch` as at 26185306 (lists of Python ints, `[1] * len` masks).
- arrow: `process_batch` returns a `pa.Table`: input_ids `pa.array(rows, list<int32>)`, attention_mask a list<int8>
  of ones on the same offsets. `_map_ranges` concatenates the ranges' tables. datasets 5.0.1 refuses a dict of Arrow
  arrays from a batched map ("returns a `dict` of types [ListArray, ListArray]"), so the table is the only Arrow form
  it takes.
- arrow_np: the same, with input_ids built from one `np.fromiter` over the ids.

| variant | map (s) | encode (s) | after the encode (s) |
|---|---|---|---|
| today | 5.647 (5.638-5.661) | 5.306 | 0.341 (0.340-0.342) |
| arrow | 5.435 (5.420-5.454) | 5.261 | 0.174 (0.173-0.174) |
| arrow_np | 5.437 (5.427-5.481) | 5.262 | 0.175 (0.175-0.176) |

- Output: identical. Same 6,187 rows, 6,543,567 tokens, the kit's digest, schema (input_ids list<int32>,
  attention_mask list<int8>), features and schema metadata, and the written shard is byte-identical (32,787,448 B,
  same sha256), once the fingerprint is the same.
- The saving in the window you named, from the encode output to the written shard, is 0.167 s per worker: 2.96% of
  the worker's 5.65 s map. The whole map drops 0.212 s (3.75%), but 0.045 s of that is in the encode itself, outside
  the change, and may be noise or less garbage collection.
- Scaled to Linux (x1.41): 0.24-0.30 s per worker. The workers run in parallel, so the clock gains about that much,
  ~2% of ~12.7 s, under the 4.67% noise margin: a screening run could not show it.
- **Under the 3% bar: stop, no stage 2, no Modal run.** It would also need `_map_ranges` and the unbalanced path to
  handle tables, and an empty batch's schema, for a gain no run can measure.

## 2026-12-06: idea E built on opt/arrow-output (Suraj); budget plan

Suraj chose to build E despite the stage 1 result above, to screen it later in one Modal job with the next ideas.
opt/arrow-output is 26185306 plus 6b5b5087, pushed to origin. No Modal run for E alone.

- **Code, 18 lines added and 9 removed in halo/:** `process_batch` (text_rows.py) returns a `pa.Table`: input_ids
  `pa.array(rows, list<int32>)` from the encodings' ids, attention_mask `ListArray.from_arrays(input_ids.offsets,
  int8 ones)`, so the mask takes the ids' offsets. `_map_ranges` (coordinated_map.py) concatenates a batched fn's
  tables and keeps the list path for the chat and per-row maps. The non-balanced map takes the table as it is:
  datasets writes it with `write_table`. A batch that keeps no row returns an empty table of the same schema, which
  writes no record batch. One paragraph in agent-docs/data/dataset-preparation.md. Tests: 150 new lines in
  tests/cpu/data/test_text_map_arrow_output.py, and 2 changed lines in test_batched_text_encode.py (`to_pydict()`).
  174 lines added and 12 removed in all. No pyproject.toml or uv.lock change.
- **Byte-identical to 26185306** (Mac harness, Halo's code from each tree, first 3,000 sample rows): Gemma 4, Qwen3
  and gpt-oss x balanced (one worker's ranges map) and plain (`dataset.map`) x truncation on and off x max_length 64
  and 4096. All 24 cases have the same rows, tokens, ids, schema, features and written-file sha256.
- **Tests** (one process, on the Mac): the 23 tests in the new file pass. They compare the written file's sha256
  with the list output's on the word tokenizer and on the three release tokenizers, balanced and plain, with
  truncation on and off at max_length 64. They also cover the empty batch, the all-rejected batch, a document of zero
  ids (kept with its EOS, dropped without one), and the dict path of `_map_ranges`. The 8 single-process tests of
  test_batched_text_encode.py pass. Its 5 `tokenize_dataset` tests use workers and run on Modal only. ruff check and
  format pass. The static convention checks pass (test_test_conventions, test_module_docstring_length,
  test_references_resolve). Locally the three release tokenizers came from the rows' tokenizer files, Qwen3-4B's for
  Qwen3. On Modal they load from the HF cache, and `load_cached_tokenizer` skips a tokenizer it does not find, so the
  job must download Qwen/Qwen3-0.6B, google/gemma-4-26B-A4B-it and unsloth/gpt-oss-20b-BF16 tokenizers first. A
  skipped test is reported as skipped, never as passed.
- **Mutation checks**, each run against both test files:

| mutation | result |
|---|---|
| int32 mask instead of int8 | 22 tests fail |
| mask offsets that miss the EOS slot | 19 fail |
| EOS dropped | 19 fail |

- **Timing on the finished code** (one worker's share as in stage 1, 26185306 vs 6b5b5087, interleaved, 3 repeats):
  the map drops from 5.635 s to 5.473 s, a saving of 0.162 s (2.9%). The time after the encode drops from 0.348 s
  to 0.188 s. All six runs wrote the same file (sha256 7218b8801482c422).
  Scaled to Linux (x1.41), that is ~0.23 s off a ~12.7 s clock, ~1.8%: under the 4.67% noise margin of one row.

**Budget plan (Suraj).** Balance $9.76, floor $5: $4.76 to spend.
- Reserve ~$2.5 for one final run at the end: base db5cca3f vs the final head, all 5 rows.
- That leaves ~$2.26 for screening. E and the next ideas are screened in ONE Modal job with chained points
  (26185306 -> E -> next idea -> ...), so setup and the test gate are paid once. Each job still needs approval.
- Keep rule: keep a change if its median gain is positive, the slowest head run beats the median base run, all
  checks pass, and its code is small and general.

## 2026-12-06: E kept; keep rule addition; what the combined job downloads (Suraj)

- **E is kept** (Suraj). Its scripts are in this folder (serial_profile.py, arrow_out.py, e_verify.py, e_shim.py),
  their results in results/idea-e/. serial_profile.py had 8 ruff errors (an unused import, unused loop names, an
  unused variable, a function-local import); fixed, with no change to what it measures.
- **Keep rule, addition.** Every screening point also reports CPU seconds per launch from result.json (median and
  spread). A change whose wall-clock gain is inside noise is kept if its median wall gain is positive, its CPU
  seconds are lower than the base median in every head repeat, and its output is byte-identical.
- **The combined Modal job** downloads the Qwen/Qwen3-0.6B, google/gemma-4-26B-A4B-it and unsloth/gpt-oss-20b-BF16
  tokenizers before the gate, and reports a skipped test as skipped.

## 2026-12-06: G, H and F on top of E (Suraj): only E passes

All on the Mac, Halo's code from opt/arrow-output (6b5b5087), Gemma 4 row's tokenizer and sample,
TOKENIZERS_PARALLELISM=false, a fresh process and HF_DATASETS_CACHE per repeat, variants interleaved. Scripts:
arrow_out.py (H variants) and serial_profile.py (`forksig` mode); results in results/idea-h/ and results/idea-f/.
No Halo code was written for G, H or F, so there are no branches for them.

**G (diagnostic): the row does not truncate.** preparation-fineweb-edu.yaml sets `pack_sequences: true`, and
`_row_processor` passes `truncate=not config.pack_sequences`, so `cap` is None: `ids[:cap]` cuts 0 tokens from 0
documents. The overflow past 4096 is left to the bfd packer, after the tokenize stage. Cutting it in the map would
change the tokenization row's digest, which covers the full ids. No code.

**H: Python's GC costs nothing here. Dropped.** One worker's share (as for E), 3 repeats each:

| variant | map (s), 3 repeats | median | GC collections in the map (gen 0/1/2) | GC time |
|---|---|---|---|---|
| E as built | 5.728, 5.681, 5.599 | 5.681 | 9 / 1 / 0 | 0.004 s |
| `gc.disable()` per batch, enabled in `finally` | 6.012, 5.464, 5.520 | 5.520 | 8 / 1 / 0 | 0.0005 s |
| `gc.freeze()` once before the map (as after the fork) | 5.994, 5.771, 5.566 | 5.771 | 10 / 0 / 0 | 0.005 s |

- On E's code a worker's share runs about 10 young collections, 0.004 s in all, and no full collection. The
  freeze moves 145k tracked objects to the permanent generation and changes nothing measurable. The spread between
  the medians (5.52-5.77 s) is the Mac's noise; the most H could save is the 0.004 s of GC time.
- Every run wrote the same shard (sha256 7218b8801482c422, 6,187 rows, 6,543,567 tokens).

**F: the content hash in one forked helper. Stage 1 saves 0.15 s: stop.** load_input_dataset and then the key, serial
(today) or with a helper forked before the load. The helper sends back the hash and the md5 of the `to_str()` it
hashed; at use time the parent compares that md5 with a fresh `to_str()` and always joins the helper. This guard needs
no `to_str()` in the parent before the fork, and it checks the same thing: the text the helper hashed.

| repeat | serial (s) | helper (s) | fork | load | wait | guard |
|---|---|---|---|---|---|---|
| 1 | 1.853 | 1.009 | 0.005 | 0.871 | 0.000 | 0.138 |
| 2 | 1.206 | 1.052 | 0.005 | 0.874 | 0.018 | 0.161 |
| 3 | 1.192 | 1.055 | 0.005 | 0.897 | 0.000 | 0.158 |
| median | 1.206 | 1.052 | | | | |

- Saving: 0.154 s at the median (the first serial repeat, 1.853 s, is a cold-start outlier; without it ~0.15 s).
- The key matched the inline one in every run; the helper was used every time and exited 0.
- Why it saves little: the fork takes 5 ms, but the load slows from 0.59 s to 0.87 s, probably from copy-on-write
  page faults after the fork, and the guard's `to_str()` costs 0.14-0.16 s.
- Python 3.12 warns at the fork: "DeprecationWarning: This process ... is multi-threaded, use of fork() may lead to
  deadlocks in the child" (3 OS threads exist at that point).
- Under the 0.3 s bar: no implementation, no tests.

**Proposed Modal job (not started; needs approval).** Only E passed, so it has one point.
- Point: 26185306 -> E (6b5b5087), gemma4-26b-a4b-tokenization-cpu16, 5 interleaved repeats per side, all kit checks.
- Before the gate: download the Qwen/Qwen3-0.6B, google/gemma-4-26B-A4B-it and unsloth/gpt-oss-20b-BF16 tokenizer
  files. Gate on 6b5b5087 (`-m cpu`, xdist -n8): ruff; the touched test files test_text_map_arrow_output and
  test_batched_text_encode; the 3 coordinated_map gloo files (test_coordinated_op_not_main_first,
  test_coordinated_operation_failure, test_multinode_dataset_loading). A skipped test is reported as skipped. Any
  failure: no timing.
- Report: wall gain, noise margin, kit checks, and CPU seconds per launch from result.json (median, spread), for the
  keep rule's CPU-seconds addition.
- Estimate: setup and ruff ~$0.10; tokenizer downloads ~1 min ~$0.03; gate ~4-5 min ~$0.15 (5 files; the final run's
  9 files took 5 min 44 s); the point ~$0.37 (run 9 and the final run's per-row cost). ~$0.65, ~$0.80 with the 20%
  margin, worst ~$1.10 with a preemption rerun. Balance $9.76 -> >= ~$8.65; the ~$2.5 final-run reserve and the $5
  floor untouched.

## Modal run 10: screening E (approved by Suraj); new floor $2

- G, H and F dropped (Suraj). **New floor: $2** (Suraj). Balance $9.76; ~$2.5 kept for the final run.
- Approved as proposed: point e = gemma4-26b-a4b-tokenization-cpu16, base 26185306 vs head 6b5b5087 (E), 5
  interleaved repeats per side, all kit checks; CPU seconds per launch reported from result.json.
- Before the gate: the Gemma 4, Qwen/Qwen3-0.6B and unsloth/gpt-oss-20b-BF16 tokenizer files (modal_bench.py's
  gate download now takes all three). Gate on 6b5b5087 (`-m cpu`, xdist -n8): ruff; test_text_map_arrow_output,
  test_batched_text_encode; test_coordinated_op_not_main_first, test_coordinated_operation_failure,
  test_multinode_dataset_loading. Skipped tests are reported as skipped. Any failure: no timing.
- Estimate: ~$0.65, ~$0.80 with the 20% margin, worst ~$1.10. Balance $9.76 -> >= ~$8.65.

### Run 10 result: E kept (inside the kit's noise, passes the keep rule; cost ~$0.63)

- Gate on 6b5b5087 (`-m cpu`, xdist -n8, ~10 min): ruff passed; 65 tests passed, 0 failed, 0 skipped, no retry. The
  three tokenizers downloaded first; the 12 release-tokenizer cases of test_text_map_arrow_output ran (none skipped).
- Point e, gemma4-26b-a4b-tokenization-cpu16, base 26185306 vs head 6b5b5087, 5 interleaved repeats per side. All four
  kit checks passed on every repeat: inputs, batch_digests (byte-identical ids), cold_launches, whole_launch.

| side | text-tokens/s, 5 repeats | median | tokenize clock (s), median | CPU s per launch, median (spread) |
|---|---|---|---|---|
| base 26185306 | 6,286,311 6,381,827 6,504,136 6,262,962 6,141,883 | 6,286,311 | 16.47 | 169.81 (166.07-177.33, 6.6%) |
| head E | 6,688,297 6,713,481 6,541,087 6,407,938 6,638,348 | 6,638,348 | 15.60 | 161.17 (157.35-162.94, 3.5%) |

- Gain +5.6% at the median; noise margin 5.97%, so the kit rates it within noise (speedup counted as 1.000). The kit's
  report: "Seconds the head's median saves in the clock and from launch to exit: whole sample 0.9/1.1".
- Keep rule: median gain positive (yes); slowest head (6,407,938) beats the median base (6,286,311) (yes); every head
  repeat's CPU seconds (157-163) below the base median (169.81) (yes); byte-identical output (batch_digests, yes); code
  small and general (18+/9- in halo/). **E is kept.**
- Note: the same commit, 26185306, ran 22% slower here than as the final run's head (6.29M vs 8.06M tokens/s). The
  container differs from run to run, so only the interleaved base/head comparison within one run counts.
- Cost: ~$0.63 (billing report, 13:00 UTC bucket; the job ran 13:35-13:57). Balance $9.76 - $0.63 = **~$9.13**. Floor
  $2, ~$2.5 kept for the final run.
- Saved in results/run10-e/ (result.json, report.txt, gate.txt).

## 2026-12-06: where Gemma 4's encode goes, and three ideas (no code yet)

**The pipeline** (Gemma 4's tokenizer.json, tokenizers 0.23.1):
- normalizer `Replace(" " -> "▁")`;
- pre-tokenizer `Split(" ", merged_with_previous)`;
- model BPE: 262,144 tokens, 514,906 merges, `byte_fallback: true`, `fuse_unk: true`, `ignore_merges: false`, no
  dropout, no word affixes; the cache capacity is not in the file, so it is the default 10,000;
- 24 added tokens, all special, none normalized, none with lstrip, rstrip or single_word, none containing " " or
  "▁".

The normalizer replaces every space before the pre-tokenizer runs, so `Split(" ")` never fires. BPE then merges each
whole document as one word, and its word cache never helps: a document is far longer than the cache keeps. In a map
worker, `encode_batch_fast` runs each document in turn (TOKENIZERS_PARALLELISM=false, one thread). Per document it
does three things:
- it finds the added tokens in the raw text;
- it normalizes the rest into a NormalizedString, which keeps an alignment entry per byte;
- it pre-tokenizes (here, nothing) and runs BPE over the result. "Fast" skips only the final offsets.

Qwen3 (NFC, a byte-level regex split) and gpt-oss (no normalizer, `ignore_merges: true`) have neither quirk.

**Measured on the Mac** (encode_ideas.py, Halo's code at E). Each variant changes only how the backend encodes,
during the map. One worker's share, 6 runs per variant (3 interleaved, then 3 in reverse order); then the whole
sample once per variant, single process:

| variant | share map, median (range) | vs E | share CPU s | whole sample map | ids |
|---|---|---|---|---|---|
| E as built | 5.738 (5.49-6.08) | | 5.61 | 90.6 s | reference |
| exact word split (856e2be6's pattern) | 4.855 (4.69-5.79) | +18.2% | 4.79 | | same |
| split + BPE cache resized to 65,536 | 4.442 (4.25-5.55) | +29.2% | 4.37 | 66.7 s | same |
| normalizer done by `str.replace` in Python | 4.670 (4.54-5.10) | +22.9% | 4.59 | 76.0 s | same |
| `str.replace` + split | 3.786 (3.71-4.29) | +51.6% | 3.74 | 57.2 s | same |

"Same" means 100,000 rows, 103,527,061 tokens, one kit digest (911411887189a64c) and one written-file sha256 for all
four whole-sample runs, and the same for every share run. Restoring the normalizer and the pre-tokenizer, and
resizing the cache, leave `to_str()` unchanged, so the map's cache key does not change. 856e2be6's pattern for Gemma 4
is `(?<![>▁])▁+`; it takes 0.073 s to compute.

Linux figures below assume the encode is ~59% of the clock and that the Mac's encode saving carries over 1:1. They are
upper bounds: the old split's +11.6% on this Mac was -9.7% on Linux.

**Idea I: do the space replacement in Python.** When the backend's normalizer is exactly a String `Replace`, apply
it with `str.replace` before the call and set the normalizer to None for the call only, restored in `finally`.
- Exact when no added token that is matched on the raw text contains the pattern or its replacement, and no added
  token strips or bounds on whitespace (lstrip, rstrip, single_word). Both hold for Gemma 4. Otherwise the stock path.
- Saving: the share's encode drops 19% on the Mac (whole sample: map 90.6 -> 76.0 s). Up to ~11% of the clock on
  Linux, ~+12% tokens/s.
- Why it may carry over: it removes work (the per-byte alignments of the NormalizedString) and adds none.
- Risk: a missed exactness condition on some other tokenizer. If the restore ever failed, the tokenizer's state and
  map key would change, so it must run in `finally`. Offsets would be wrong, but this path asks for none.
- Free test: the whole-sample ids (done: identical). Tokenizers with a space-containing added token or an lstrip
  token, which must fall back. Qwen3 and gpt-oss, which have no Replace normalizer and must not change.
  `to_str()` before and after a batch (done: identical).

**Idea II: the exact word split again, on top of E, with a larger BPE cache.** 856e2be6's split pattern, attached
for the encode only, and the cache resized to 65,536 in the parent, which the forked workers inherit.
- Saving: on the Mac, split alone +18% on the share, +29% with the cache (whole sample 90.6 -> 66.7 s). Up to ~14% of
  the clock on Linux.
- Does the batched encode change its Linux result of -9.7%? Not proven, but two things differ from that run:
  - That run encoded each row through `tokenizer(text)`, which keeps offsets. The batched fast path skips the final
    offsets, which the split multiplies (about one pre-token per word).
  - That run sent the tokenizer to its workers by pickle, which resets the cache to 10,000. The fork path now keeps
    the parent's tokenizer, so a resized cache reaches the workers.

  The split's own cost per document is unchanged: a lookbehind regex (`(?<![>▁])▁+`, Oniguruma) and one
  NormalizedString per word. So the sign on Linux is open. Only a Modal point can settle it; the Mac could not last
  time.
- Risk: the Linux result above. Also, `_resize_cache` is a private tokenizers API, and the pattern costs 0.073 s per
  process.
- Free test: whole-sample ids (done: identical); the Qwen3 and gpt-oss pipelines must not change (gpt-oss has
  `ignore_merges`, so the old code already declined it).

**Idea III: I and II together.** +51.6% on the Mac share, whole sample 90.6 -> 57.2 s, ids identical. Up to ~21% of
the clock on Linux. Same risks as I and II.

Suggested next screening, if approved: one job with chained points, E -> E+I -> E+I+II. That separates I, which is
likely to carry over, from II, the one that failed on Linux before.

## 2026-12-06: I and II have each failed on Linux before (Suraj)

Both ideas above were tried before, and each time the Mac and Linux disagreed:
- **Idea I is the literal normalizer of 7cb54d36**, reverted in 5ad7025a. On the Mac it gave +6.3% (4 workers, 5
  interleaved pairs, spread 0.7% each side). On Linux, Modal run 4 measured +0.4%, inside a 7.0% noise margin (head
  b052d007 against 008734a6, the same head without it).
- **Idea II is the word split of afd5a7ee** (with 09abd23c and 934800fb), reverted in 856e2be6. On the Mac it gave
  +11.6% (6 ABBA pairs, inside that Mac's 19-39% spread). On Linux, Modal attempt 3 measured 0.931 and 0.903
  (-9.7%, outside noise).

The risk notes above were missing this; it is the main risk of both ideas. Why the result may differ now (Suraj
agrees these are worth a Linux test):
- Both old versions encoded row by row through `tokenizer(text)`, which computes offsets for every pre-token. The
  batched `encode_batch_fast` computes none.
- The old split reached its workers by pickle, which resets the BPE cache to 10,000 entries. The fork path now keeps
  the parent's tokenizer, and the cache is resized per batch anyway (commit 3 below).
- After ideas 1-2, A, 3 and E, the encode is a larger share of the clock (~59%), so the same encode saving moves the
  clock more.

Only a Linux run can settle it.

## 2026-12-06: I, the split and the cache built on E (opt/encode-ideas)

opt/encode-ideas: three commits on 6b5b5087 (E), pushed to origin. All in halo/data/pipeline/text_rows.py, used by
the batched text map only; tests in tests/cpu/data/test_text_encode_paths.py; one paragraph in
agent-docs/data/dataset-preparation.md. Net over the three: 115 lines added and 5 removed in halo/; 206 test lines.

| commit | what | halo/ lines |
|---|---|---|
| 8ce8cb21 (E+I) | `resolve_literal_normalizer`: a normalizer that is one literal-string `Replace` runs as `str.replace`, with the backend's normalizer off for the call. Checked when the map is built: no added token holding the pattern or its replacement, none with lstrip, rstrip or single_word. Otherwise the stock path. | +45 -4 |
| e1e92e00 (E+I+split) | `resolve_word_split`: 856e2be6's exact split, appended to the pre-tokenizer for the call. Only on the Python normalizer path, for a plain BPE (no dropout, affixes, ignore_merges) whose pre-tokenizer leaves words joined. For Gemma 4: `(?<![>▁])▁+`. | +53 -6 |
| 56b1031c (+cache) | `_bpe_word_cache`: the BPE word cache resized to 65,536 for each split encode, then back to tokenizers' default of 10,000. **Private API**: tokenizers 0.23.1 resizes a built model only through `BPE._resize_cache` (the public `cache_capacity` is a constructor argument), and the size has no getter and is not serialized. Said in the commit and the doc. | +28 -6 |

Every swapped part (normalizer, pre-tokenizer, cache size) is restored in a `finally` after each batch. Resizing per
batch keeps the gain: on the share, 3.29 s per batch against 3.46 s resized once and 3.86 s with no resize. One
range (about 100 documents) fills the cache.

**Whole sample, single process, Mac** (encode_ideas.py `stock` at each commit's tree;
results/encode-ideas/whole_sample_ids_by_commit.jsonl):

| tokenizer | E | +I | +split | +cache | ids |
|---|---|---|---|---|---|
| Gemma 4 | 88.6 s | 71.5 s | 57.3 s | 51.4 s | same at every commit: 100,000 rows, 103,527,061 tokens, digest 911411887189a64c, file 460edcf6686eea2e |
| Qwen3 | 106.0 s | 103.7 s | 103.1 s | 104.9 s | same (stock path): 103,997,880 tokens, digest 1b7e3b4003ae5db6 |
| gpt-oss | 80.1 s | 79.7 s | 79.6 s | 80.2 s | same (stock path): 100,674,116 tokens, digest c3b9ee5e18dcb0be |

**Tests** (one process, on the Mac, with e_shim; the release tokenizers are the rows' files):
- test_text_encode_paths.py (23 tests) checks:
  - the Python normalizer and the split give the same ids, on a toy word-level and a toy BPE tokenizer and on the
    three release tokenizers;
  - Qwen3 and gpt-oss resolve to the stock path; Gemma 4 resolves to `(" ", "▁")` and the pattern above;
  - 8 tokenizers that fail a normalizer condition and 6 that fail a split condition fall back;
  - the kit's tokenizer hash (sha256 of `to_str()`) and the map's content key are unchanged after a batch and after
    an encode that raised;
  - the cache is resized for the block and restored after an error, and the split encode runs inside it, also when
    it raises.
- With E's text-map tests: 54 passed. The 5 `tokenize_dataset` tests use workers: Modal only.
- ruff check and format pass on the changed files; whole-tree ruff (local 0.15.1) shows the same findings as at E.
  The static convention checks pass.
- Mutation checks, each run against the three text-map test files; each fails at least one test:

| commit | mutation | tests failing |
|---|---|---|
| I | normalizer not restored | 7 |
| I | lstrip condition dropped | 1 |
| I | added-token content check dropped | 2 |
| I | text not replaced | 7 |
| split | pre-tokenizer not restored | 1 |
| split | split without the lookbehind (cuts inside `>▁</`, ids change) | 2 |
| split | dropout and ignore_merges not checked | 2 |
| split | joined-words check dropped | 1 |
| cache | size not restored | 1 |
| cache | encode outside the cache block | 2 |
| cache | restored to the large size | 1 |

**Proposed Modal job (not started; needs approval).** One job, three chained points on gemma4-26b-a4b-tokenization-
cpu16, 5 interleaved repeats per side, all kit checks, CPU seconds per launch reported:
- i: 6b5b5087 (E) -> 8ce8cb21 (E+I)
- s: 8ce8cb21 -> e1e92e00 (E+I+split)
- c: e1e92e00 -> 56b1031c (E+I+split+cache)

Gate once, on the final head 56b1031c: the other heads are its prefixes. modal_bench.py now takes `--gate-refs`, and
a failed gate then stops every point of the chain. Before the gate, the three tokenizers are downloaded. The gate
runs ruff, then (`-m cpu`, xdist -n8) test_text_encode_paths, test_text_map_arrow_output, test_batched_text_encode
and the 3 coordinated_map gloo files. Skipped tests are reported as skipped. Each point gets the keep rule on its
own.

Estimate, at run 10's ~$0.029 per container-minute:
- setup and downloads ~4 min;
- ruff and the gate ~10 min;
- 3 points ~11 min each (run 10's point and report);
- ~47 min in all, ~$1.35, ~$1.60 with the 20% margin, worst ~$2.00 with a preemption rerun.

Balance ~$9.13 -> >= ~$7.1; the ~$2.5 final-run reserve and the $2 floor untouched.

## 2026-12-06: why the split is exact, and two more commits (opt/encode-ideas)

**The argument.** tokenizers' BPE, with no dropout and `ignore_merges` false, starts a word from its characters (a
character missing from the vocabulary becomes byte tokens under byte fallback, or the unknown token), then applies
merges by rank, each joining two adjacent tokens into the token `a + b`. A cut between positions p-1 and p changes
the ids only if some merge would join a token ending at p-1 with one starting at p. Splitting the word before p
gives the same merges in the same order on each side, so the ids match unless such a merge exists. A cut point is a
"▁" run's start, so the right part `b` starts with "▁" and the left part `a` does not end with it. For a text
character before the run, `a` ends in that character, so the lookbehind has to exclude every last character `a` can
have.

**Proven by a full scan, not the sample.** Over all 514,906 of Gemma 4's merges, exactly one has `b` starting with
"▁" and `a` not ending with it: `(">", "▁</")`. No merge holds any of the 256 byte tokens, and none of the 24 added
tokens holds "▁" or a space (added tokens are matched on the raw text first, so the split never sees them). The
lookbehind `(?<![>▁])` keeps every cut that merge could cross. Gemma's pre-tokenizer `Split(" ")` never fires on
either path, since no space is left. The test
`test_gemma4_has_one_merge_across_a_marker_run_and_the_split_keeps_it` runs this scan on the release tokenizer.

**A gap the scan showed, in the general resolver.** `resolve_word_split` takes the character before an inner "▁"
from the token's string. When that part ends in a byte token (`<0xA9>`) or the unknown token, the string ends in ">"
while the text holds another character, so the lookbehind would allow a cut the stock encode merges across. Gemma 4
is not affected (no byte token merges), but another BPE could be. e9e1580e makes the resolver refuse such a
tokenizer, with a test on two toy BPEs where the unguarded pattern changes the ids.

**Hard text.** `test_gemma4_gives_the_stock_ids_on_difficult_text` compares Gemma 4's ids with the stock encode,
batched and one text at a time, for I alone and I with the split. The texts:
- code, HTML and `>` before spaces;
- CJK with a full-width space, Arabic with Arabic digits, emoji with skin tones, ZWJ and flags;
- runs of spaces, tabs, newlines and `\r\n`;
- leading and trailing spaces, a text of only spaces, and an empty string;
- a literal "▁" already in the text;
- combining, zero-width and no-break characters;
- private-use characters (byte fallback) and the eos token;
- a 3,000-character word.

**Cache docs.** f1132d42 says, in the doc and the docstring, that after each call the cache is set to the default
of 10,000, not to the size it had: tokenizers has no getter, so a size set before the map is lost.

**Checks.**
- The three text-map files pass locally: 59 passed, plus 5 worker tests deselected that run on Modal.
- Each new mutation fails a test:
  - guard dropped: 2 tests fail;
  - only the unk half dropped: 1;
  - lookbehind dropped: 4, the hard-text test among them;
  - marker left out of the lookbehind: 6;
  - only the first space replaced: 5, both hard-text cases among them.
- The screening job measures 56b1031c. e9e1580e changes only `resolve_word_split`, which runs once when the map is
  built, and gives Gemma 4 the same pattern; f1132d42 is docs.

## 2026-12-06: Modal run 11, the chained screen of I, the split and the cache (Suraj approved)

One job (`run11-isc`, spawned 16:27:39 UTC, call fc-01M962XE1E67CR9Q7YW9ZHN2KR), gemma4-26b-a4b-tokenization-cpu16,
5 interleaved repeats per side, all kit checks. Gate on 56b1031c only (`--gate-refs`): ruff passed, 88 tests passed,
0 failed, 0 skipped (results/run11-isc/gate.txt). The whole-tree ruff at the end passed too (ruff 0.9.10). Cost about
$1.41 on the billing report (estimate $1.60 with the margin); the app was stopped after the last step. Balance about
$9.13 -> about $7.72.

`keep_rule.py results/run11-isc i s c` gives:

| point | base -> head | text-tokens/s median base / head | gain | noise margin | head slowest | CPU s median base / head | head CPU max | checks | keep |
|---|---|---|---|---|---|---|---|---|---|
| i | 6b5b5087 -> 8ce8cb21 (I) | 6,708,917 / 7,249,825 | +8.06% (outside noise) | 6.44% | 7,144,987 | 161.07 / 139.30 (-13.5%) | 142.81 | all pass | **yes**, by wall |
| s | 8ce8cb21 -> e1e92e00 (split) | 7,062,657 / 7,143,383 | +1.14% (in noise) | 5.74% | 6,208,587 | 146.51 / 135.94 (-7.2%) | 145.72 | all pass | **yes**, by the CPU addition only |
| c | e1e92e00 -> 56b1031c (cache) | 7,512,552 / 7,699,572 | +2.49% (in noise) | 5.85% | 7,597,075 | 130.21 / 121.30 (-6.8%) | 125.29 | all pass | **yes**, by wall and by CPU |

- **i** is the first Linux result to agree with the Mac on this idea. Run 4's +0.4% came from the per-row
  `tokenizer(text)` path; the batched encode and the larger encode share change the picture, as expected.
- **s is a borderline keep.** Its slowest head repeat, 6,208,587, is far below the base median, so the wall rule fails.
  It passes the CPU addition: the median gain is positive, every head repeat's CPU seconds is below the base median
  (the highest, 145.72, against 146.51: 0.8 s), and the output is byte-identical (batch digests pass). The 0.8 s
  repeat is the same launch as the slow wall repeat. The -9.7% of attempt 3 did not recur.
- **c** passes the wall rule even inside noise: every head repeat beats the base median.
- **Cumulative, estimated:** the product of the medians' ratios gives about +12% text-tokens/s and about -25% CPU
  seconds over E. These are chained estimates, not one measurement: each point's base sits in a different
  stretch of the job, and the same commit measured 7,249,825 as i's head and 7,062,657 as s's base (2.6% drift).
  The final run (base db5cca3f against the final head, all 5 rows) measures the whole of it directly.

No commit is dropped. opt/encode-ideas stays as it is: 8ce8cb21, e1e92e00, 56b1031c, then e9e1580e (the
byte-fallback guard and the hard-text tests, the same pattern for Gemma 4) and f1132d42 (the cache docs).

## 2026-12-06: the split and cache as one decision; is the map less balanced?

Suraj: I is a clear keep. The split and the cache are one decision (the cache needs the split), and the split passed
only by the CPU rule. CPU fell about 14% over s and c, wall only about 3.6%: is that a less balanced map?

**What run 11 recorded.** No end time per worker: each launch has the kit's recording.json (the whole launch) and its
log. The log has the map's start and end (`[map operation (tokenizing train)]`) and datasets' tqdm bar. The bar ticks
once per finished range (1,024 ranges, 64 per worker) and gives elapsed time in whole seconds. Its updates come about
every 0.1 s, so `map_tail.py` places each one within its second and reads, per launch:
- the map's time;
- when half the ranges were done;
- how long the last 10% and the last 5% of ranges took.

The output is in results/run11-isc/map_tail.txt. Medians:

| point | clock (`tokenize_s`) base / head | map base / head | outside the map | half the ranges done | last 5% of ranges |
|---|---|---|---|---|---|
| i | 15.43 / 14.28 | 11.01 / 9.61 | 4.42 / 4.67 | 5.78 / 5.22 | 0.72 / 0.75 |
| s | 14.66 / 14.49 | 10.00 / 9.74 | 4.65 / 4.75 | 5.33 / 5.10 | 0.57 / 0.83 |
| c | 13.78 / 13.45 | 8.99 / 8.65 | 4.79 / 4.79 | 4.88 / 4.60 | 0.57 / 0.78 |

Three things separate CPU from wall over s and c:
1. **About 4.7 s of the 13.5-15 s clock is outside the map** (load, filter, the parent's work) and does not move. The
   map itself fell 6.3% (10.00 -> 9.74, 8.99 -> 8.65), which dilutes to about 3.4% of the clock.
2. **The map's end moved less than its middle.** Half the ranges finished about 10% sooner (5.33 -> 5.10,
   4.88 -> 4.60), the last one only 6.3% sooner. The last 5% of ranges took about 0.2-0.26 s longer at s and c, but
   not at i. In s's slow repeat (6.21M) the last 10% took 3.11 s: one worker straggled for about 2 s.
3. **CPU seconds count only busy time.** A worker that finishes early and waits for the last one adds no CPU, so a
   longer tail shows in wall time but not in CPU.

**Is the work less balanced? Not on the Mac.** `worker_shares.py` timed each of the 16 workers' shares (64 contiguous
text-balanced ranges, as datasets shards them) one after another in one process, at E+I (8ce8cb21) and at the full
head (f1132d42), twice each (results/run11-isc/worker-shares/):

| tree | median share | slowest share | slowest / median | whole sample |
|---|---|---|---|---|
| E+I | 4.493 s | 4.545 s | 1.012 | 71.9 s |
| full head | 3.155 s | 3.229 s | 1.023 | 50.6 s |

Every share got 28-31% faster (head / E+I between 0.693 and 0.723). The split and cache do not make the text-balanced
ranges less balanced in work: the spread stays within this Mac's repeat-to-repeat noise (1.02-1.05 in single
runs). So the Linux tail is not explained by the range balance. What the logs cannot separate is whether one
worker runs slower under 16-way contention (memory bandwidth, the shared cache) or the end of the map (the last
writes, the parent's collection) costs more. The Mac/Linux gap in size remains: about 30% less work per share on the
Mac, 6.3% less map time on Linux.

**Proposed check job (not started; Suraj sends the dashboard balance first).** One point on
gemma4-26b-a4b-tokenization-cpu16, 10 interleaved repeats per side, all kit checks:
- base 8ce8cb21 (E+I): no later commit touches only I, since e9e1580e is the split's guard plus the hard-text test
  and f1132d42 is the cache docs;
- head f1132d42 (split, cache, guard, docs).

Gate on f1132d42 only: ruff, then the 3 text-map test files (`-m cpu`, xdist -n8). Before the gate the three
tokenizers are downloaded; skipped tests are reported as skipped.

Keep the pair only if:
- the median wall gain is positive;
- every head repeat's CPU seconds are below the base median;
- all checks pass.

Otherwise the final head is E+I. Every launch log also goes through `map_tail.py`.

Estimate, from run 11's times ($1.41 over about 44 min, about $0.032 per container-minute):
- setup, downloads and ruff about 5 min;
- the 3-file gate about 4 min (run 11's 6-file gate took 5 min 38 s);
- 22 launches of about 41 s plus about 3 min for the point, about 18 min;
- the closing ruff and download about 2 min.

That is about 29 min, about $0.93, about $1.12 with the 20% margin, and about $2.25 at worst with a preemption rerun.
The final run, base db5cca3f against the chosen head, all 5 rows, 5 repeats, follows the decision.

## 2026-12-07: the scoring rule, and the final tokenization head is E+I (Suraj)

**Organizer rule (apsys, Discord, Dec 6):** the 35 gain points use the e2e gain on one full run, data preparation
plus one training pass on the kit's 100k FineWeb-Edu sample. Data preparation is about 0.5% of that run, so a
data-prep speedup moves the e2e gain very little. Organizer, same thread: "use the data-processing row as your main
one".

**Decision (Suraj): no split + cache check job.** Under that rule the split and the cache add almost nothing to the
e2e gain, for about 80 lines in halo/ and a private tokenizers API. The proposed 10-repeat check (about $1.12) is
not run.
- **Final tokenization head: E+I, 8ce8cb21**, on the new branch final/e-plus-i, pushed to origin.
- The split, the cache, the byte-fallback guard and their docs stay on opt/encode-ideas (56b1031c...f1132d42), with
  no reverts.
- The hard-text test's normalizer-only case tests I, so it goes on final/e-plus-i as its own commit. It is held
  until it can run: on 2026-12-07 a temp-folder cleanup removed the local Gemma tokenizer files and most of the
  scratch venv.
- Main row in the manifest: the data-processing row, gemma4-26b-a4b-data-processing-cpu16.

**Balances (Suraj, 2026-12-07):** Modal $207.65, with the $200 competition credits applied (Suraj confirms on the
dashboard); HuggingFace $150. The SFT step-time work (competition/analysis/gemma-sft/) uses a Modal floor of $10.

## 2026-12-07: final run final-eplusi stopped at the gate (no row timed)

- Base db5cca3f against head 02e52ec8 (final/e-plus-i), 5 rows, 5 repeats. The job sat in Modal's queue for about 13
  minutes, then ran clone, host, hf_download and ruff (all exit 0).
- The gate failed: 152 tests, 1 failure, not retried. The failing test was
  `tests/cpu/data/test_map_callable_pickler.py::test_a_captured_tokenizer_pickles_alike_in_every_launch`. Its launch
  subprocess exited 1 with `TypeError: Object of type ListScalar is not JSON serializable`.
- Cause: a test bug, from E (6b5b5087). The text map returns an Arrow table since E, so the launch's
  `process_batch(...)["input_ids"][0]` is a pyarrow ListScalar, and `json.dumps` refuses it. Run 10 and run 11 did
  not gate this file, so the break went unseen until now.
- Fix: f8ea0f23 on final/e-plus-i, `.as_py()` on that one value. halo/ is unchanged since 8ce8cb21. Checked on the
  Mac in one process: the rebuilt callable gives `[9259, 1902, 236761, 1]`, equal to the stock encode plus EOS. The
  test's two-worker map runs on Modal only.
- Cost: about $0.30 (CPU). App stopped. The rerun on head f8ea0f23 waits for approval.

## 2026-12-07: every caller of E's Arrow-table return, checked (head f8ea0f23)

E changed `build_text_batch_processor`'s return type from a dict of lists to a `pa.Table`. I grepped halo/, scripts/
and tests/ for `build_text_batch_processor`, `process_batch`, `encode_text_ids` and `_map_ranges`.

Production code:
- `halo/data/preprocessed/tokenization.py` `_row_processor` is the only production caller of
  `build_text_batch_processor`, in text mode. `tokenize_dataset` hands it to `coordinated_map(batched=True)`, and
  `halo/data/preprocessed/preparation.py` and the kit's `preparation.py` reach it through `tokenize_dataset`. The
  map has two paths:
  - **Balanced** (num_proc above 1, a string column): `_map_ranges` concatenates the ranges' tables, and
    `datasets.map` writes a `pa.Table` (it allows Mapping, `pa.Table` and DataFrame). Tested by
    test_text_map_arrow_output.py, `balanced=True`.
  - **Plain** (one process, a DatasetDict, or no balance column): `datasets.map` gets the table straight from the
    processor. Tested by the same tests, `balanced=False`.

  After the map, text mode uses only `len(tokenized)` and `_bake_labels`, which read through the Dataset, not the
  table.
- `encode_text_ids` has no production caller besides `process_batch`.
- `_map_ranges` has no production caller besides `coordinated_map`. A dict-returning batched function still extends
  lists (`test_ranges_of_a_dict_map_are_extended_as_lists`).

Not affected:
- Runtime tokenization uses `build_chat_row_processor`, which is unchanged: SFT (`scripts/training/sft.py`),
  `halo/entrypoints/data_setup.py` (preference, GRPO and eval data) and chat-mode preprocessing.
- Runtime text rows go through TRL's `dataset_text_field`, and classification has its own map.
- Packing runs after the map, on the written Dataset.
- `tree_rows.process_batch` and `vlm` `_process_batch` are other functions that share the name.

Tests: test_text_encode_paths, test_batched_text_encode, test_text_map_arrow_output and test_rejection_sentinels read
the table with `.column(...)` / `.to_pylist()`, and passed in the gate. test_map_callable_pickler's launch was the one
caller left on the dict form, fixed in f8ea0f23.

Rerun gate, per Suraj: ruff, then the whole tests/cpu/data folder with `-m cpu`, which holds the 3 gloo files.
modal_bench.py's `--seed-hub` first runs the repo's own seed, `python -m tests.common.hub_seed`, and sets
`HALO_TEST_REQUIRE_HUB_CACHE=1`, so a seedable repo missing from the cache fails its test instead of skipping it.

## 2026-12-07: final run final-eplusi-2, the submitted run (base db5cca3f, head f8ea0f23)

Gate:
- the repo's Hub seed, with `HALO_TEST_REQUIRE_HUB_CACHE=1`, then ruff;
- the whole tests/cpu/data folder with `-m cpu`, which holds the 3 gloo files: **2,223 tests, 0 failures, 0 errors,
  38 skipped.**

The skips:
- 32 are model cases those tests leave out by design: a model class with no flash support (20), GatedDeltaNet or
  other mixers that read the varlen set (10), a forward that drops the varlen set (2). They are in
  test_one_document_flash_varlen.py and test_packing_flash_varlen_kwargs.py.
- 6 are `google/gemma-3-4b-it`, a gated repo the seed leaves out (`GATED_REPOS`).

Rows, 5 interleaved repeats per side, every check passing on every repeat (inputs, batch_digests, cold_launches,
whole_launch):

| row | base | head | gain | launch to exit, base/head (s) |
|---|---|---|---|---|
| gemma4-26b-a4b-data-processing-cpu16 (main) | 2,530.0 rows/s | 5,842.5 rows/s | **2.309** | 67.0 / 44.3 |
| gemma4-26b-a4b-tokenization-cpu16 | 2,679,366 tok/s | 6,873,519 tok/s | 2.565 | 65.9 / 43.4 |
| gpt-oss-20b-tokenization-cpu16 | 3,464,314 tok/s | 6,351,887 tok/s | 1.834 | 55.8 / 42.5 |
| qwen3-4b-tokenization-cpu16 | 3,112,114 tok/s | 6,653,697 tok/s | 2.138 | 60.1 / 40.9 |
| qwen3-4b-data-processing-cpu16 | 2,671.7 rows/s | 5,341.3 rows/s | 1.999 | 65.7 / 46.8 |

All points are outside noise. The result.json and report.txt of each row, plus gate.txt, status.txt and
preflight.log, are in results/final-eplusi-2/. The 10 MB interpreter.json files are left out of the repo.

Cost: about $4.43 (Modal's hourly report, app ap-RkTeOJ4xVL). That is above the $4 estimate with margin: the gate
over the whole folder took about 40 minutes. The first attempt, final-eplusi, cost $0.30.

## 2026-12-07: the manifest filled from final-eplusi-2 (Suraj), on final/e-plus-i

- The competition folder of final/ideas-1-2 is mirrored onto final/e-plus-i, the branch of the final head.
- `fill_result.py ~/halo-scratch/fe2/final-eplusi-2 results/final-eplusi-2 competition/submission.yaml gemma-dp`
  copied the five reports and result.json files into results/final-eplusi-2/<row>/, checked each block against its
  result.json, and wrote the main row's block verbatim (`seed: null` kept) and the five result.json paths as
  `artifacts`.
- Set by hand, as Suraj gave them:
  - `run.command`: `compare.py measure gemma4-26b-a4b-data-processing-cpu16`;
  - `optimization.category`: data-processing;
  - `extra.reference_row`: the data-processing row;
  - `run.hardware`: empty.
- Also updated for the eight-change head: the title, the description and the partner line (18 runs, $26.98).
- **`run.minutes` is null.** README: the time of `run.command` from an empty scratch root and HF cache, the download
  included. No log shows it. The final run ran `compare.py run` after the Hub seed had filled the cache, and the kit
  logs each launch from start to exit, not the command from empty. It is not estimated.
- SUBMISSION.md (version 7) and WRITEUP_v6.md describe the E+I head:
  - new sections 3.7 (E) and 3.8 (I), and 3.9 with the final numbers;
  - section 4 with the other rows, and section 5 with the split and cache left out;
  - section 8: the full data gate, the caller audit and the first attempt's test bug;
  - section 10: Modal costs.
