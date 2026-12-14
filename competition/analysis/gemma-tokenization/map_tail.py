# ruff: noqa: T201
"""Range-completion curve of the text map from datasets' tqdm bar in each launch.log: per launch, the map's time
(the log's own timestamps) and the time the last 10% / 5% of the 1,024 ranges took, base vs head per point."""

import glob
import re
import statistics as st
import sys
from datetime import datetime
from pathlib import Path

BAR = re.compile(r"tokenizing train \(num_proc=16\):\s+\d+%\|[^|]*\|\s*(\d+)/1024 \[(\d+):(\d+)<")
TS = re.compile(r"^(\S+ \S+) INFO \[map operation \(tokenizing train\)\] Main \(rank 0\)(\.\.\.| completed)", re.M)


def curve(text):
    prints = [(int(n), int(m) * 60 + int(s)) for n, m, s in BAR.findall(text)]
    by_sec = {}
    for n, sec in prints:
        by_sec.setdefault(sec, []).append(n)
    pts = []
    for sec, ns in sorted(by_sec.items()):
        for k, n in enumerate(ns):
            pts.append((sec + k / len(ns), n))  # prints spread evenly through their second
    return pts


def t_at(pts, n):
    return next(t for t, c in pts if c >= n)


def launch(path):
    text = Path(path).read_text()
    stamps = [datetime.strptime(a, "%Y-%m-%d %H:%M:%S,%f") for a, _ in TS.findall(text)]
    pts = curve(text)
    end = t_at(pts, 1024)
    return {
        "map_s": (stamps[1] - stamps[0]).total_seconds(),
        "bar_end": end,
        "last10": end - t_at(pts, 922),
        "last5": end - t_at(pts, 973),
        "half": t_at(pts, 512),
    }


root = sys.argv[1]
for label in sys.argv[2:]:
    print(f"== {label}")
    for side in ("base", "head"):
        runs = [launch(p) for p in sorted(glob.glob(f"{root}/{label}/sample/{side}-*/launch.log"))]
        med = {k: st.median(r[k] for r in runs) for k in runs[0]}
        print(
            f"  {side}: map s {med['map_s']:.2f}  bar end {med['bar_end']:.2f}  half at {med['half']:.2f}  "
            f"last 10% {med['last10']:.2f} s ({med['last10'] / med['bar_end']:.1%})  last 5% {med['last5']:.2f} s  "
            f"| last10 per repeat {[round(r['last10'], 2) for r in runs]}"
        )
