# ruff: noqa: T201
"""Per rank and per profiled step, from torch.profiler's Chrome traces (`<label>-rankNN.trace.json[.gz]`): the step's
wall time (its ProfilerStep#N range), the GPU busy time (the union of every kernel, memcpy and memset), the part of
it in communication kernels (NCCL, DeepEP), the idle time, the kernel count (a launch-bound step has many short
kernels), the host syncs (cudaStreamSynchronize, cudaDeviceSynchronize, aten::_local_scalar_dense, aten::nonzero,
aten::item) and the time inside Halo's named ranges (ep.dispatch, ep.expert_compute, ep.combine,
grad_sync.reduce_bucketed). Then the top kernels by total time over the window. Usage:
  python trace_busy.py <trace_dir> [--json out.json]"""

import argparse
import gzip
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

GPU_CATEGORIES = frozenset({"kernel", "gpu_memcpy", "gpu_memset"})
COMM = re.compile(r"nccl|deep_ep|intranode|internode|all_?gather|reduce_?scatter|all_?reduce|alltoall", re.I)
SYNCS = (
    "cudaStreamSynchronize",
    "cudaDeviceSynchronize",
    "cudaEventSynchronize",
    "aten::_local_scalar_dense",
    "aten::nonzero",
    "aten::item",
)
RANGES = ("ep.dispatch", "ep.expert_compute", "ep.combine", "grad_sync.reduce_bucketed")
STEP = re.compile(r"ProfilerStep#(\d+)")
TOP_KERNELS = 20


def load_events(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as handle:
        return json.load(handle)["traceEvents"]


def union_length(intervals: list[tuple[float, float]]) -> float:
    """Total length covered by ``intervals`` (start, end), overlaps counted once."""
    total, end = 0.0, float("-inf")
    for start, stop in sorted(intervals):
        if stop <= end:
            continue
        total += stop - max(start, end)
        end = stop
    return total


def clipped(intervals: list[tuple[float, float]], low: float, high: float) -> list[tuple[float, float]]:
    return [(max(start, low), min(stop, high)) for start, stop in intervals if stop > low and start < high]


def analyze_rank(events: list[dict]) -> dict:
    """Per-step numbers for one rank's trace, times in milliseconds."""
    complete = [event for event in events if event.get("ph") == "X" and "dur" in event]
    steps = sorted(
        (int(match.group(1)), event["ts"], event["ts"] + event["dur"])
        for event in complete
        if event.get("cat") == "user_annotation" and (match := STEP.fullmatch(event.get("name", "")))
    )
    gpu = [
        (event["ts"], event["ts"] + event["dur"], event["name"])
        for event in complete
        if event.get("cat") in GPU_CATEGORIES
    ]
    busy = [(start, stop) for start, stop, _ in gpu]
    comm = [(start, stop) for start, stop, name in gpu if COMM.search(name)]
    host = [(event["ts"], event["name"]) for event in complete if event.get("name") in SYNCS]
    ranges = [
        (event["ts"], event["ts"] + event["dur"], event["name"])
        for event in complete
        if event.get("name") in RANGES and event.get("cat") in ("gpu_user_annotation", "user_annotation")
    ]
    rows, kernel_time = [], Counter()
    for number, start, stop in steps:
        # The GPU runs behind the host: a step's kernels end up to the next step's start, so the window is the host
        # range of this step to the start of the next (the last step to its own end).
        following = [s for n, s, _ in steps if n > number]
        high = min(following) if following else stop
        window = high - start
        in_step = [(s, e, name) for s, e, name in gpu if e > start and s < high]
        for s, e, name in in_step:
            kernel_time[name] += min(e, high) - max(s, start)
        busy_us = union_length(clipped(busy, start, high))
        comm_us = union_length(clipped(comm, start, high))
        named = defaultdict(float)
        for s, e, name in ranges:
            if e > start and s < high:
                named[name] += min(e, high) - max(s, start)
        rows.append(
            {
                "step": number,
                "wall_ms": window / 1e3,
                "busy_ms": busy_us / 1e3,
                "busy_share": busy_us / window if window else None,
                "comm_ms": comm_us / 1e3,
                "idle_ms": (window - busy_us) / 1e3,
                "kernels": len(in_step),
                "syncs": dict(Counter(name for ts, name in host if start <= ts < high)),
                "ranges_ms": {name: value / 1e3 for name, value in sorted(named.items())},
            }
        )
    window_total = sum(row["wall_ms"] for row in rows) * 1e3
    top = [
        {"kernel": name[:120], "ms_per_step": value / 1e3 / max(len(rows), 1), "share": value / window_total}
        for name, value in kernel_time.most_common(TOP_KERNELS)
    ]
    return {"steps": rows, "top_kernels": top}


def summarize(rows: list[dict]) -> dict:
    """Medians over the profiled steps; the first one is left out when there are more than two (it may hold the
    profiler's own start-up)."""
    kept = rows[1:] if len(rows) > 2 else rows

    def median(key):
        return statistics.median(row[key] for row in kept) if kept else None

    return {
        "steps": len(kept),
        "wall_ms": median("wall_ms"),
        "busy_ms": median("busy_ms"),
        "busy_share": median("busy_share"),
        "comm_ms": median("comm_ms"),
        "idle_ms": median("idle_ms"),
        "kernels": median("kernels"),
        "syncs_per_step": {name: statistics.median(row["syncs"].get(name, 0) for row in kept) for name in SYNCS},
        "ranges_ms": {name: statistics.median(row["ranges_ms"].get(name, 0.0) for row in kept) for name in RANGES},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace_dir", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    traces = sorted(args.trace_dir.rglob("*rank*.trace.json*"))
    if not traces:
        raise SystemExit(f"no *rank*.trace.json[.gz] under {args.trace_dir}")
    report = {}
    for path in traces:
        result = analyze_rank(load_events(path))
        result["summary"] = summarize(result["steps"])
        report[path.name] = result
        s = result["summary"]
        print(f"== {path.name}: {s['steps']} steps (median)")
        print(
            f"   wall {s['wall_ms']:.1f} ms  GPU busy {s['busy_ms']:.1f} ms ({s['busy_share']:.1%})  "
            f"comm {s['comm_ms']:.1f} ms  idle {s['idle_ms']:.1f} ms  kernels {s['kernels']:.0f}"
        )
        print(f"   ranges ms {', '.join(f'{k} {v:.1f}' for k, v in s['ranges_ms'].items())}")
        print(f"   syncs/step {', '.join(f'{k} {v:g}' for k, v in s['syncs_per_step'].items() if v)}")
        for kernel in result["top_kernels"][:10]:
            print(f"   {kernel['ms_per_step']:8.2f} ms/step {kernel['share']:6.1%}  {kernel['kernel']}")
    if args.json:
        args.json.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
