# ruff: noqa: T201
"""Copy a Modal run's kit output into the submission: each row's report and result.json into results/<run>/<row>/,
and the manifest's `result:` block verbatim from the main row's `compare.py report`, after checking its numbers
against that row's result.json. The template's `seed: null` stays. Nothing in the block is typed by hand.
Usage: fill_result.py RUN_DIR RESULTS_DIR MANIFEST MAIN_LABEL"""

import json
import shutil
import sys
from pathlib import Path

import yaml


def report_block(report: str) -> list[str]:
    """The lines of the report's `result:` block, from `result:` to the end, trailing blanks dropped."""
    lines = report.splitlines()
    start = lines.index("result:")
    block = lines[start:]
    while block and not block[-1].strip():
        block.pop()
    return block


def check_block(block: dict, result: dict) -> None:
    """Raise if the block's numbers are not result.json's."""
    if block["repeats"] != result["repeats"]:
        raise ValueError(f"repeats: block {block['repeats']} vs result.json {result['repeats']}")
    labels = [point["label"] for point in block["points"]]
    if labels != [point["point"] for point in result["points"]]:
        raise ValueError(f"points: block {labels} vs result.json {[p['point'] for p in result['points']]}")
    for mine, theirs in zip(block["points"], result["points"], strict=True):
        for key, rate in (("baseline", "base_rate"), ("value", "head_rate")):
            if abs(mine[key] - theirs[rate]) > 0.05 + 1e-9:
                raise ValueError(f"{mine['label']} {key}: block {mine[key]} vs result.json {theirs[rate]}")


def main() -> None:
    run_dir, results_dir, manifest, main_label = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
    artifacts = []
    main_block = None
    for label_dir in sorted((run_dir / "results").iterdir()):
        result = json.loads((label_dir / "result.json").read_text())
        report = (run_dir / f"compare_report_{label_dir.name}.log").read_text()
        target = results_dir / result["row"]
        target.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(label_dir / "result.json", target / "result.json")
        (target / "report.txt").write_text(report)
        artifacts.append(str(target / "result.json"))
        block = report_block(report)
        check_block(yaml.safe_load("\n".join(block))["result"], result)
        print(f"{result['row']}: report and result.json copied, block checked")
        if label_dir.name == main_label:
            main_block = block
    if main_block is None:
        raise ValueError(f"no results for {main_label} in {run_dir}")

    text = manifest.read_text()
    start = text.index("\nresult:\n") + 1
    end = text.index("\n\n# ---", start) + 1
    seeded = []
    for line in main_block:
        seeded.append(line)
        if line.startswith("  repeats:"):
            seeded.append("  seed: null")
    text = text[:start] + "\n".join(seeded) + "\n" + text[end:]
    listed = ", ".join(f'"{path}"' for path in artifacts)
    head, tail = text.split("\nartifacts: [", 1)
    text = head + f"\nartifacts: [{listed}]" + tail[tail.index("]") + 1 :]
    parsed = yaml.safe_load(text)
    if parsed["result"]["seed"] is not None or parsed["artifacts"] != artifacts:
        raise ValueError("the manifest did not take the block or the artifacts as written")
    manifest.write_text(text)
    print(f"{manifest}: result block from {main_label}, artifacts {len(artifacts)}")


if __name__ == "__main__":
    main()
