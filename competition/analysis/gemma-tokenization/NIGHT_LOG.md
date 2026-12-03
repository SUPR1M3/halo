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
