# ruff: noqa: T201
"""The full Python stack of each distinct call site of the named host ops in one profiled step of a rank trace
recorded with Python stacks, with how often each site ran in that step. Usage:
  python trace_stack.py <rank trace.json[.gz]> <op name>[,<op name>...] [step]"""

import sys
from collections import Counter
from pathlib import Path

from trace_phases import STEP, load, stacks_at


def main() -> None:
    path, names = Path(sys.argv[1]), set(sys.argv[2].split(","))
    events = [event for event in load(path) if event.get("ph") == "X" and "dur" in event]
    steps = sorted(
        (int(match.group(1)), event["ts"], event["ts"] + event["dur"])
        for event in events
        if event.get("cat") == "user_annotation" and (match := STEP.fullmatch(event.get("name", "")))
    )
    number = int(sys.argv[3]) if len(sys.argv) > 3 else steps[len(steps) // 2][0]
    _, start, stop = next(step for step in steps if step[0] == number)
    hits = [event for event in events if event["name"] in names and start <= event["ts"] < stop]
    sites = Counter()
    for tid in {event["tid"] for event in hits}:
        frames = sorted(
            (
                (event["ts"], event["ts"] + event["dur"], event["name"])
                for event in events
                if event["tid"] == tid
                and event.get("cat") in ("python_function", "user_annotation")
                and not STEP.fullmatch(event["name"])
            ),
            key=lambda interval: (interval[0], -interval[1]),
        )
        mine = [event for event in hits if event["tid"] == tid]
        for event, stack in zip(mine, stacks_at(frames, [event["ts"] for event in mine]), strict=True):
            sites[(event["name"], stack[-14:])] += 1
    print(f"step {number}: {len(hits)} calls of {sorted(names)} at {len(sites)} sites")
    for (name, stack), count in sites.most_common():
        print(f"\n== {count} x {name}")
        for frame in stack:
            print(f"   {frame}")


if __name__ == "__main__":
    main()
