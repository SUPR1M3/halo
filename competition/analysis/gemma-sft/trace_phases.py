# ruff: noqa: T201
"""The section 3 map from one rank's torch.profiler trace recorded with Python stacks: per profiled step, GPU kernel
time by phase (the Python frame or thread that launched the kernel) and by kernel family, the GPU's idle gaps with the
Python frame the main thread was in when each gap began, and the host syncs by the Halo frame that called them.
Host times carry the profiler's cost (with_stack); kernel times do not. Usage:
  python trace_phases.py <rank trace.json[.gz]> [--json out.json]"""

import argparse
import gzip
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

GPU = frozenset({"kernel", "gpu_memcpy", "gpu_memset"})
STEP = re.compile(r"ProfilerStep#(\d+)")
# The first rule whose pattern matches a frame of the launch's stack, outermost first, names the phase.
PHASES = (
    ("optimizer", re.compile(r"adamw_bf16\.py|optim/|Optimizer\.step|lr_scheduler")),
    ("clip", re.compile(r"grad_clipping\.py|clip_grad")),
    ("metrics/logging", re.compile(r"world_metrics\.py|callbacks/efficiency\.py|on_log|_maybe_log|log_metrics")),
    ("grad_sync", re.compile(r"grad_sync\.py")),
    ("data", re.compile(r"_prepare_input|DataLoader\.__next__|_next_data|collat|token_metrics\.py\(\d+\): __next__")),
)
FAMILIES = (
    ("deepep dispatch", r"deep_ep.*dispatch"),
    ("deepep combine", r"deep_ep.*combine"),
    ("deepep other", r"deep_ep"),
    ("nccl reduce-scatter", r"nccl.*ReduceScatter"),
    ("nccl all-gather", r"nccl.*AllGather"),
    ("nccl all-reduce", r"nccl.*AllReduce"),
    ("nccl other", r"nccl"),
    ("adam", r"adam"),
    ("grouped gemm", r"GroupProblem|grouped|_grouped_mm"),
    ("flex attention bwd", r"flex_attention_backward"),
    ("flex attention fwd", r"flex_attention"),
    ("sdpa/flash/cudnn attention", r"fmha|flash|cudnn|attention|efficient_attention|sdpa"),
    ("dense gemm", r"nvjet|gemm|Gemm|cutlass|sm90_xmma|sm100|cublas"),
    ("glu", r"glu"),
    ("rms norm", r"rms|norm"),
    ("permute/sort/route", r"permute|sort|route|gather_reduce|scatter|index|topk|radix"),
    ("loss/logits", r"cross_entropy|logprob|softcap|lse|liger"),
    ("reduce", r"reduce_kernel|reduce"),
    ("multi_tensor_apply", r"multi_tensor"),
    ("elementwise", r"elementwise|vectorized|unrolled|Functor"),
    ("memcpy", r"Memcpy|memcpy"),
    ("memset", r"Memset|memset"),
    ("compiled (triton)", r"triton"),
)
FAMILY_RES = [(name, re.compile(pattern)) for name, pattern in FAMILIES]
SYNC_RUNTIME = frozenset(
    {"cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaEventSynchronize", "cudaMemcpy", "cudaStreamWaitEvent"}
)
SYNC_OPS = frozenset({"aten::item", "aten::_local_scalar_dense", "aten::nonzero", "aten::is_nonzero"})
GAP_US = 100.0
TOP = 25


def family(name: str) -> str:
    for label, pattern in FAMILY_RES:
        if pattern.search(name):
            return label
    return "other"


def load(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as handle:
        return json.load(handle)["traceEvents"]


def stacks_at(intervals: list[tuple[float, float, str]], points: list[float]) -> list[tuple[str, ...]]:
    """The enclosing frames, outermost first, of each point; ``intervals`` (start, end, name) nest properly."""
    order = sorted(range(len(points)), key=points.__getitem__)
    out: list[tuple[str, ...]] = [()] * len(points)
    stack: list[tuple[float, str]] = []
    i = 0
    for index in order:
        point = points[index]
        while i < len(intervals) and intervals[i][0] <= point:
            start, end, name = intervals[i]
            while stack and stack[-1][0] <= start:
                stack.pop()
            stack.append((end, name))
            i += 1
        while stack and stack[-1][0] <= point:
            stack.pop()
        out[index] = tuple(name for _, name in stack)
    return out


def phase_of(stack: tuple[str, ...], main: bool) -> str:
    for label, pattern in PHASES:
        if any(pattern.search(frame) for frame in stack):
            return label
    if not main:
        return "backward (autograd thread)"
    if any("backward" in frame for frame in stack):
        return "backward (main thread)"
    if any("nn.Module:" in frame for frame in stack):
        return "forward"
    return "other (main thread)"


def caller(stack: tuple[str, ...]) -> str:
    """The innermost Halo frame, else the innermost non-torch frame, else the innermost frame."""
    for frame in reversed(stack):
        if frame.startswith("halo/"):
            return frame
    for frame in reversed(stack):
        if not frame.startswith(("torch/", "<built-in", "nn.Module")):
            return frame
    return stack[-1] if stack else "(none)"


def analyze(events: list[dict]) -> dict:
    complete = [event for event in events if event.get("ph") == "X" and "dur" in event]
    steps = sorted(
        (int(match.group(1)), event["ts"], event["ts"] + event["dur"], event["tid"])
        for event in complete
        if event.get("cat") == "user_annotation" and (match := STEP.fullmatch(event.get("name", "")))
    )
    main_tid = steps[0][3]
    launches = {}
    for event in complete:
        if event.get("cat") in ("cuda_runtime", "cuda_driver") and "correlation" in event.get("args", {}):
            launches[event["args"]["correlation"]] = (event["ts"], event["tid"])
    gpu = [event for event in complete if event.get("cat") in GPU]
    python = defaultdict(list)
    for event in complete:
        if event.get("cat") in ("python_function", "user_annotation") and not STEP.fullmatch(event.get("name", "")):
            python[event["tid"]].append((event["ts"], event["ts"] + event["dur"], event["name"]))
    for intervals in python.values():
        intervals.sort(key=lambda interval: (interval[0], -interval[1]))
    # The phase of each GPU event, from the stack of its launch.
    by_tid = defaultdict(list)
    for index, event in enumerate(gpu):
        launch = launches.get(event.get("args", {}).get("correlation"))
        if launch is not None:
            by_tid[launch[1]].append((index, launch[0]))
    phases = ["(no launch)"] * len(gpu)
    for tid, items in by_tid.items():
        found = stacks_at(python.get(tid, []), [ts for _, ts in items])
        for (index, _), stack in zip(items, found, strict=True):
            phases[index] = phase_of(stack, tid == main_tid)
    syncs = [
        event
        for event in complete
        if (event.get("cat") == "cuda_runtime" and event["name"] in SYNC_RUNTIME)
        or (event.get("cat") == "cpu_op" and event["name"] in SYNC_OPS)
    ]
    sync_stacks = {}
    for tid in {event["tid"] for event in syncs}:
        mine = [event for event in syncs if event["tid"] == tid]
        for event, stack in zip(mine, stacks_at(python.get(tid, []), [e["ts"] for e in mine]), strict=True):
            sync_stacks[id(event)] = stack
    per_step = []
    for number, start, stop, _ in steps:
        following = [s for n, s, _, _ in steps if n > number]
        high = min(following) if following else stop
        mine = [
            (index, event)
            for index, event in enumerate(gpu)
            if event["ts"] < high and event["ts"] + event["dur"] > start
        ]
        by_phase, by_family = Counter(), Counter()
        intervals = []
        for index, event in mine:
            begin, end = max(event["ts"], start), min(event["ts"] + event["dur"], high)
            by_phase[phases[index]] += end - begin
            by_family[family(event["name"])] += end - begin
            intervals.append((begin, end))
        intervals.sort()
        gaps, cursor = [], start
        for begin, end in intervals:
            if begin - cursor >= GAP_US:
                gaps.append((cursor, begin))
            cursor = max(cursor, end)
        if high - cursor >= GAP_US:
            gaps.append((cursor, high))
        gap_frames = Counter()
        for (begin, end), stack in zip(gaps, stacks_at(python.get(main_tid, []), [b for b, _ in gaps]), strict=True):
            gap_frames[caller(stack)] += end - begin
        sync_count = Counter()
        for event in syncs:
            if start <= event["ts"] < high:
                sync_count[f"{event['name']} <- {caller(sync_stacks[id(event)])}"] += 1
        busy = sum(end - begin for begin, end in _union(intervals))
        per_step.append(
            {
                "step": number,
                "wall_ms": (high - start) / 1e3,
                "busy_ms": busy / 1e3,
                "gaps": len(gaps),
                "gap_ms": sum(end - begin for begin, end in gaps) / 1e3,
                "by_phase_ms": {key: value / 1e3 for key, value in by_phase.items()},
                "by_family_ms": {key: value / 1e3 for key, value in by_family.items()},
                "gap_frames_ms": {key: value / 1e3 for key, value in gap_frames.items()},
                "syncs": dict(sync_count),
            }
        )
    return {"main_tid": main_tid, "steps": per_step}


def _union(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[list[float]] = []
    for begin, end in sorted(intervals):
        if merged and begin <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([begin, end])
    return [(begin, end) for begin, end in merged]


def medians(steps: list[dict], key: str) -> dict[str, float]:
    kept = steps[1:] if len(steps) > 2 else steps
    names = {name for step in kept for name in step[key]}
    return dict(
        sorted(
            ((name, statistics.median(step[key].get(name, 0) for step in kept)) for name in names),
            key=lambda item: -item[1],
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    result = analyze(load(args.trace))
    steps = result["steps"]
    kept = steps[1:] if len(steps) > 2 else steps
    print(f"== {args.trace.name}: {len(kept)} steps (medians; the first profiled step left out)")
    for key in ("wall_ms", "busy_ms", "gaps", "gap_ms"):
        print(f"   {key} {statistics.median(step[key] for step in kept):.1f}")
    for key, title in (
        ("by_phase_ms", "GPU time by launching phase (ms/step)"),
        ("by_family_ms", "GPU time by kernel family (ms/step)"),
        ("gap_frames_ms", f"GPU idle gaps >= {GAP_US:g} us, by the main thread's frame at the gap (ms/step)"),
        ("syncs", "host syncs per step, by caller"),
    ):
        print(f"-- {title}")
        for name, value in list(medians(steps, key).items())[:TOP]:
            print(f"   {value:9.2f}  {name}")
    result["medians"] = {key: medians(steps, key) for key in ("by_phase_ms", "by_family_ms", "gap_frames_ms", "syncs")}
    if args.json:
        args.json.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
