# ruff: noqa: T201, SIM115
"""Numbers from a trace_stage.py run: the main process's phases, each map worker's busy fraction and gaps, the payload
transfer (task pickle and send in the main process, wait, receive and load in each worker), GC, and the synchronized
CPU dips (moments when most workers' CPU drops at once) next to GC events and system counters.
Usage: analyze_map.py TRACE_DIR"""

import collections
import glob
import json
import statistics
import sys


def main(trace: str) -> None:
    summary = json.load(open(f"{trace}/summary.json"))
    t0, t1 = summary["clock_ns"]
    events = [json.loads(line) for path in glob.glob(f"{trace}/events-*.jsonl") for line in open(path)]
    gaps = json.load(open(f"{trace}/gaps.json"))
    s = lambda ns: round(ns / 1e9, 2)  # noqa: E731
    out = {"stage_s": summary["stage_s"], "variant": summary["variant"]}

    main_events = [e for e in events if e["role"] == "main"]
    phases = collections.defaultdict(float)
    for e in main_events:
        phases[(e["op"], e["phase"])] += e["end"] - e["start"]
    out["main_phases_s"] = {f"{op}/{phase}": s(ns) for (op, phase), ns in sorted(phases.items()) if ns >= 5e6}
    gc_main = [e for e in main_events if e["phase"] == "gc"]
    out["main_gc"] = {"count": len(gc_main), "s": s(sum(e["end"] - e["start"] for e in gc_main))}

    ops = {e["op"]: e for e in main_events if e["phase"] == "operation"}
    out["operations_s"] = {op: s(e["end"] - e["start"]) for op, e in ops.items()}
    out["before_map_s"] = s(ops["map"]["start"] - t0)

    workers = [lane for lane in gaps["lanes"] if lane["name"] == "map worker"]
    map_s = (ops["map"]["end"] - ops["map"]["start"]) / 1e9
    busy = []
    for lane in workers:
        idle = {"start": 0.0, "inside": 0.0, "tail": 0.0}
        for gap in lane["gaps"]:
            idle[gap["where"]] += gap["seconds"]
        work = map_s - sum(idle.values())
        busy.append(
            {
                "pid": lane["pid"],
                "busy_in_map": round(work / map_s, 3),
                **{f"idle_{k}": round(v, 2) for k, v in idle.items()},
            }
        )
    out["map_s"] = round(map_s, 2)
    out["workers"] = {
        "busy_in_map_median": statistics.median(w["busy_in_map"] for w in busy),
        "idle_start_s": [min(w["idle_start"] for w in busy), max(w["idle_start"] for w in busy)],
        "idle_inside_s": [min(w["idle_inside"] for w in busy), max(w["idle_inside"] for w in busy)],
        "idle_tail_s": [min(w["idle_tail"] for w in busy), max(w["idle_tail"] for w in busy)],
        "encode_s": [min(w["encode_s"] for w in workers), max(w["encode_s"] for w in workers)],
        "arrow_write_s": [min(w["arrow_write_s"] for w in workers), max(w["arrow_write_s"] for w in workers)],
        "shard_s": [min(w["shard_s"] for w in workers), max(w["shard_s"] for w in workers)],
    }
    # Busy over the whole clock: each worker's busy seconds over (stage x workers), the kit's CPU-s per pinned CPU-s
    # counts the same thing plus the filter pass and the main process.
    worker_busy_s = sum(w["busy_in_map"] * map_s for w in busy)
    out["map_worker_busy_over_clock"] = round(worker_busy_s / (len(busy) * summary["stage_s"]), 3)

    sends = sorted(
        (e for e in main_events if e["phase"] in ("task pickle", "task send") and e["op"] == "map"),
        key=lambda e: e["start"],
    )
    pickles = [e for e in sends if e["phase"] == "task pickle"]
    sent = [e for e in sends if e["phase"] == "task send"]
    if sent:
        out["task_transfer"] = {
            "tasks": len(sent),
            "bytes_each_mb": round(sent[0]["bytes"] / 2**20, 1),
            "pickle_s_total": s(sum(e["end"] - e["start"] for e in pickles)),
            "send_s_total": s(sum(e["end"] - e["start"] for e in sent)),
            "first_send_to_last_send_end_s": s(sent[-1]["end"] - pickles[0]["start"]),
            "send_s_each": [s(e["end"] - e["start"]) for e in sent],
        }
    loads = [
        e for e in events if e["op"] == "map" and e["phase"] in ("task load", "unpickle", "task wait and receive")
    ]
    by_phase = collections.defaultdict(list)
    for e in loads:
        by_phase[e["phase"]].append((e["end"] - e["start"]) / 1e9)
    out["worker_task_s"] = {phase: [round(min(v), 2), round(max(v), 2)] for phase, v in by_phase.items()}

    gc_workers = [e for e in events if e["role"] in ("worker", "forked") and e["phase"] == "gc" and e["op"] == "map"]
    out["worker_gc"] = {
        "count": len(gc_workers),
        "s_total": s(sum(e["end"] - e["start"] for e in gc_workers)),
        "longest_s": s(max((e["end"] - e["start"] for e in gc_workers), default=0)),
    }

    # Synchronized dips: 50 ms ticks where at least 3/4 of the map workers sit below 50% CPU while their shard runs.
    cpu = collections.defaultdict(dict)
    for line in open(f"{trace}/cpu.jsonl"):
        sample = json.loads(line)
        cpu[sample["t"]][sample["pid"]] = sample["cpu"]
    shard = {e["pid"]: (e["start"], e["end"]) for e in events if e["phase"] == "shard" and e["op"] == "map"}
    first_batch = {}
    for e in events:
        if e["phase"] == "batch" and e["op"] == "map":
            first_batch[e["pid"]] = min(first_batch.get(e["pid"], e["start"]), e["start"])
    dips = []
    for t, by_pid in sorted(cpu.items()):
        running = [pid for pid in shard if first_batch.get(pid, 1 << 62) + 2e8 < t < shard[pid][1] - 2e8]
        if len(running) >= max(4, len(shard) * 3 // 4):
            low = [pid for pid in running if by_pid.get(pid, 100) < 50]
            if len(low) >= len(running) * 3 // 4:
                dips.append(t)
    clusters = []
    for t in dips:
        if clusters and t - clusters[-1][-1] <= 1.5e8:
            clusters[-1].append(t)
        else:
            clusters.append([t])
    system = [json.loads(line) for line in open(f"{trace}/system.jsonl")]

    def near(t, window=3e8):
        return [x for x in system if abs(x["t"] - t) <= window]

    dip_report = []
    for cluster in clusters:
        t = cluster[0]
        around = near(t)
        gc_hits = [e for e in gc_workers if e["start"] - 1e8 <= t <= e["end"] + 1e8]
        dip_report.append(
            {
                "at_s": s(t - t0),
                "ticks": len(cluster),
                "workers_in_gc": len({e["pid"] for e in gc_hits}),
                "dirty_mb": [x.get("dirty_mb") for x in around][:7],
                "write_mb_delta": (around[-1]["write_mb"] - around[0]["write_mb"])
                if around and around[0].get("write_mb") is not None
                else None,
                "system_cpu": [x["cpu"] for x in around][:7],
            }
        )
    out["synchronized_dips"] = dip_report
    if len(clusters) > 1:
        out["dip_interval_s"] = [s(b[0] - a[0]) for a, b in zip(clusters, clusters[1:], strict=False)]
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
