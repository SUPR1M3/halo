# ruff: noqa: T201
"""Screening only: the per-step table of an interleaved chain (modal_sft.py's ``chain``). Each step against the one
before it at each point, with the kit's own rules from scripts/benchmarks/reference/judging.py: the noise margin, and
a speedup only outside it. Also each step's peak memory, its step-1 loss, and whether its batches match step 0's.
Run from the root of a checkout with that kit on PYTHONPATH.

    python chain_report.py <run dir> <commit,commit,...> <point,point,...> <repeats>
"""

import json
import statistics
import sys
from pathlib import Path

from scripts.benchmarks.reference.judging import noise_margin


def main() -> None:
    run, commits, points, repeats = Path(sys.argv[1]), sys.argv[2].split(","), sys.argv[3].split(","), int(sys.argv[4])
    print("step commits: " + ", ".join(f"s{i}={c}" for i, c in enumerate(commits)))
    print(
        "| point | step | median tok/s/GPU | vs previous | noise | verdict | peak alloc GiB | peak reserved GiB "
        "| step-1 loss | same batches as s0 |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for point in points:
        runs = {}
        for step in range(len(commits)):
            found = []
            for k in range(1, repeats + 1):
                path = run / f"m_{point}_{k}_s{step}" / "measure.json"
                if path.exists():
                    found.append(json.loads(path.read_text()))
            runs[step] = found
        for step, found in runs.items():
            if not found:
                print(f"| {point} | s{step} | missing | | | | | | | |")
                continue
            rates = [m["rate"] for m in found]
            median = statistics.median(rates)
            alloc = max(m.get("peak_mem_allocated_gib", float("nan")) for m in found)
            reserved = max(m.get("peak_mem_reserved_gib", float("nan")) for m in found)
            losses = sorted({round(m.get("step1_loss", float("nan")), 6) for m in found})
            same = {m["batch_digests_sha256"] for m in found} == {m["batch_digests_sha256"] for m in runs[0]}
            previous = [m["rate"] for m in runs.get(step - 1, [])]
            if step == 0 or len(previous) < 3 or len(rates) < 3:
                ratio, margin, verdict = "", "", "base" if step == 0 else "too few repeats"
            else:
                change = median / statistics.median(previous)
                margin_value = noise_margin(previous, rates)
                within = abs(change - 1) < margin_value
                ratio = f"{change:.4f}"
                margin = f"{margin_value:.1%}"
                verdict = "within noise" if within else ("faster" if change > 1 else "SLOWER")
            print(
                f"| {point} | s{step} | {median:.1f} ({len(rates)}) | {ratio} | {margin} | {verdict} | {alloc:.2f} "
                f"| {reserved:.2f} | {', '.join(f'{x:.6f}' for x in losses)} | {same} |"
            )


if __name__ == "__main__":
    main()
