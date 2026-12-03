# ruff: noqa: T201, SIM115
"""Swimlane timeline of a trace_stage.py run: one lane per process (main, then each operation's workers and its
manager), phases as colored bars, each worker batch split into encode / row build / the rest, the process's CPU %
(50 ms samples) as a line under its lane, and every idle gap of 0.2 s or more marked with its seconds. Writes
timeline.svg and gaps.json into the trace directory. No plotting library: SVG by hand.
Usage: plot_map.py TRACE_DIR"""

import collections
import glob
import json
import sys

COLORS = {
    "tokenizer load": "#8e6bbf",
    "sample load": "#b48ed8",
    "fingerprint": "#d9534f",
    "fingerprint (transform)": "#e8a09e",
    "payload pickle": "#c0392b",
    "pool start": "#f0ad4e",
    "manager start": "#f7d08a",
    "waiting for first result": "#e0e0e0",
    "result collection": "#f2f2f2",
    "concat": "#5bc0de",
    "unpickle": "#c0392b",
    "encode": "#2e6da4",
    "build": "#5cb85c",
    "rest": "#a6a6a6",
    "arrow write": "#f39c12",
    "task pickle": "#7f8c8d",
    "task send": "#34495e",
    "task load": "#c0392b",
    "gc": "#000000",
}
MIN_GAP_S = 0.2
LANE_H, CPU_H, LEFT, WIDTH, TOP = 30, 22, 150, 1300, 40


def load(trace: str):
    summary = json.load(open(f"{trace}/summary.json"))
    events = [json.loads(line) for path in glob.glob(f"{trace}/events-*.jsonl") for line in open(path)]
    cpu = collections.defaultdict(list)
    for line in open(f"{trace}/cpu.jsonl"):
        sample = json.loads(line)
        cpu[sample["pid"]].append((sample["t"], sample["cpu"]))
    return summary, events, cpu


def lanes_of(events):
    by_pid = collections.defaultdict(list)
    for event in events:
        by_pid[event["pid"]].append(event)
    main = [pid for pid, es in by_pid.items() if any(e["role"] == "main" for e in es)]
    rest = sorted((pid for pid in by_pid if pid not in main), key=lambda pid: min(e["start"] for e in by_pid[pid]))
    lanes = []
    for pid in main + rest:
        es = by_pid[pid]
        is_worker = any(e["phase"] == "shard" for e in es)
        name = "main" if pid in main else f"{es[0]['op']} {'worker' if is_worker else 'manager'}"
        lanes.append((pid, name, es))
    return lanes


def worker_gaps(lane_events, operation):
    """Idle stretches of a worker inside its operation: before its first work, between work, after its shard."""
    # A map worker's work is its loads, batches and writes, so idle time inside its shard shows; a filter worker
    # records no per-row batches, so its shard stands for its work.
    fine = {"task load", "unpickle", "batch", "arrow write", "gc"}
    has_batches = any(e["phase"] == "batch" for e in lane_events)
    work = sorted(
        (e["start"], e["end"]) for e in lane_events if e["phase"] in (fine if has_batches else fine | {"shard"})
    )
    busy = []
    for start, end in work:
        if busy and start <= busy[-1][1]:
            busy[-1][1] = max(busy[-1][1], end)
        else:
            busy.append([start, end])
    shard = [e for e in lane_events if e["phase"] == "shard"]
    edges = [operation["start"], *[x for interval in busy for x in interval], operation["end"]]
    gaps = []
    for i in range(0, len(edges), 2):
        start, end = edges[i], edges[i + 1]
        if (end - start) / 1e9 >= MIN_GAP_S:
            where = "start" if i == 0 else "tail" if i == len(edges) - 2 else "inside"
            gaps.append({"start": start, "end": end, "seconds": round((end - start) / 1e9, 2), "where": where})
    return gaps, shard


def main(trace: str) -> None:
    summary, events, cpu = load(trace)
    t0, t1 = summary["clock_ns"]
    scale = WIDTH / (t1 - t0)

    def x(t):
        return LEFT + (t - t0) * scale

    operations = {e["op"]: e for e in events if e["role"] == "main" and e["phase"] == "operation"}
    lanes = lanes_of(events)
    height = TOP + len(lanes) * (LANE_H + CPU_H + 8) + 120
    # Square, so macOS qlmanage renders the whole canvas into its square PNG thumbnail.
    side = max(LEFT + WIDTH + 30, height)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{side}" height="{side}" '
        'font-family="Helvetica" font-size="11">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{LEFT}" y="18" font-size="14">{summary["tokenizer"]} {summary["variant"]}, {summary["num_proc"]} '
        f"workers, {summary['platform']} ({summary['start_method']}), stage {summary['stage_s']} s, "
        f"{summary['tokens']:,} tokens</text>",
    ]
    for second in range(int((t1 - t0) / 1e9) + 1):
        tx = x(t0 + second * 1e9)
        out.append(f'<line x1="{tx:.1f}" y1="{TOP - 8}" x2="{tx:.1f}" y2="{height - 110}" stroke="#eee"/>')
        if second % 5 == 0:
            out.append(f'<text x="{tx:.1f}" y="{TOP - 10}" text-anchor="middle" fill="#888">{second}s</text>')
    report = {"summary": summary, "lanes": []}
    y = TOP
    for pid, name, es in lanes:
        out.append(f'<text x="{LEFT - 6}" y="{y + 15}" text-anchor="end">{name} {pid}</text>')
        for e in sorted(es, key=lambda e: e["start"]):
            phase = e["phase"]
            if phase in ("operation", "shard", "process start", "task wait and receive") or (
                e["role"] == "main" and phase == "arrow write"
            ):
                continue
            ex, ew = x(e["start"]), max((e["end"] - e["start"]) * scale, 0.6)
            if phase == "batch":
                total = e["end"] - e["start"]
                parts = [("encode", e["encode_ns"]), ("build", e["build_ns"])]
                parts.append(("rest", max(total - e["encode_ns"] - e["build_ns"], 0)))
                cx = ex
                for part, ns in parts:
                    w = ns * scale
                    out.append(f'<rect x="{cx:.2f}" y="{y}" width="{w:.2f}" height="{LANE_H}" fill="{COLORS[part]}"/>')
                    cx += w
                continue
            color = COLORS.get(phase, "#999")
            out.append(
                f'<rect x="{ex:.2f}" y="{y}" width="{ew:.2f}" height="{LANE_H}" fill="{color}" stroke="#fff" '
                f'stroke-width="0.3"><title>{phase} {(e["end"] - e["start"]) / 1e9:.2f}s</title></rect>'
            )
        lane = {"pid": pid, "name": name}
        if "worker" in name:
            operation = operations[es[0]["op"]]
            gaps, shard = worker_gaps(es, operation)
            lane["gaps"] = gaps
            lane["shard_s"] = round((shard[0]["end"] - shard[0]["start"]) / 1e9, 2) if shard else None
            batches = [e for e in es if e["phase"] == "batch"]
            lane["encode_s"] = round(sum(e["encode_ns"] for e in batches) / 1e9, 2)
            lane["build_s"] = round(sum(e["build_ns"] for e in batches) / 1e9, 2)
            lane["batch_s"] = round(sum(e["end"] - e["start"] for e in batches) / 1e9, 2)
            lane["arrow_write_s"] = round(
                sum(e["end"] - e["start"] for e in es if e["phase"] == "arrow write") / 1e9, 2
            )
            lane["unpickle_s"] = round(sum(e["end"] - e["start"] for e in es if e["phase"] == "unpickle") / 1e9, 2)
            for gap in gaps:
                gx, gw = x(gap["start"]), (gap["end"] - gap["start"]) * scale
                out.append(
                    f'<rect x="{gx:.2f}" y="{y}" width="{gw:.2f}" height="{LANE_H}" fill="none" stroke="#d9534f" '
                    'stroke-dasharray="3,2"/>'
                )
                out.append(
                    f'<text x="{gx + gw / 2:.1f}" y="{y + 15}" text-anchor="middle" fill="#d9534f">'
                    f"{gap['seconds']}s</text>"
                )
        report["lanes"].append(lane)
        samples = [(t, c) for t, c in cpu.get(pid, []) if t0 <= t <= t1]
        base = y + LANE_H + CPU_H + 2
        if samples:
            points = " ".join(f"{x(t):.1f},{base - min(c, 100) / 100 * CPU_H:.1f}" for t, c in samples)
            out.append(f'<polyline points="{points}" fill="none" stroke="#333" stroke-width="0.7"/>')
        out.append(f'<line x1="{LEFT}" y1="{base}" x2="{LEFT + WIDTH}" y2="{base}" stroke="#ccc"/>')
        y += LANE_H + CPU_H + 8
    legend_y = y + 20
    for i, (phase, color) in enumerate(COLORS.items()):
        lx = LEFT + (i % 6) * 230
        ly = legend_y + (i // 6) * 18
        out.append(f'<rect x="{lx}" y="{ly - 10}" width="12" height="12" fill="{color}"/>')
        out.append(f'<text x="{lx + 16}" y="{ly}">{phase}</text>')
    out.append(
        f'<text x="{LEFT}" y="{legend_y + 62}" fill="#d9534f">dashed red: a worker idle 0.2 s or more inside its '
        "operation; black line under each lane: its CPU % (0-100), 50 ms samples</text>"
    )
    out.append("</svg>")
    open(f"{trace}/timeline.svg", "w").write("\n".join(out))
    json.dump(report, open(f"{trace}/gaps.json", "w"), indent=1)
    print(
        json.dumps(
            [
                {k: v for k, v in lane.items() if k != "gaps"}
                | {"gaps": [(g["where"], g["seconds"]) for g in lane.get("gaps", [])]}
                for lane in report["lanes"]
            ],
            indent=0,
        )
    )


if __name__ == "__main__":
    main(sys.argv[1])
