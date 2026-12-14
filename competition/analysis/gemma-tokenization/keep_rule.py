# ruff: noqa: T201
"""Apply the screening keep rule to each point of a run: RESULTS_DIR holds one LABEL/result.json per point
(results/<run> here, or results/ of a run fetched from the Volume). Usage: keep_rule.py RESULTS_DIR LABEL..."""

import json
import os
import statistics as st
import sys


def _spread(values: list[float]) -> float:
    return (max(values) - min(values)) / st.median(values)


def main() -> None:
    root = sys.argv[1]
    for label in sys.argv[2:]:
        path = f"{root}/{label}/result.json"
        if not os.path.exists(path):
            print(f"{label}: no result")
            continue
        with open(path) as file:
            result = json.load(file)
        point = result["points"][0]
        base, head = point["base_repeats"], point["head_repeats"]
        base_cpu = [launch["cpu_seconds"] for launch in point["base_launches"]]
        head_cpu = [launch["cpu_seconds"] for launch in point["head_launches"]]
        base_median, head_median = st.median(base), st.median(head)
        checks = {name: check.get("pass") for name, check in point["checks"].items()}
        gain = head_median / base_median - 1
        all_pass = all(checks.values())
        keep_wall = gain > 0 and min(head) > base_median and all_pass
        keep_cpu = gain > 0 and max(head_cpu) < st.median(base_cpu) and all_pass
        print(f"{label}: {result['base_commit'][:8]} -> {result['head_commit'][:8]}")
        print(
            f"  text-tokens/s median base {base_median:,.0f}  head {head_median:,.0f}  gain {gain:+.2%}  "
            f"margin {point['noise_margin']:.2%}  within noise {point['within_noise']}"
        )
        print(f"  head slowest {min(head):,.0f} vs base median {base_median:,.0f}")
        print(
            f"  CPU s median base {st.median(base_cpu):.2f} (spread {_spread(base_cpu):.1%})  "
            f"head {st.median(head_cpu):.2f} (spread {_spread(head_cpu):.1%})  head max {max(head_cpu):.2f}  "
            f"change {st.median(head_cpu) / st.median(base_cpu) - 1:+.1%}"
        )
        print(f"  checks {checks}")
        print(f"  keep by wall: {keep_wall}  keep by the CPU addition: {keep_cpu}")


if __name__ == "__main__":
    main()
