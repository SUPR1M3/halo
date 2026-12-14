# ruff: noqa: T201
"""Run the same tests serially in a base checkout and a head checkout, each importing its own Halo, and pass only if
every test that fails on the head also fails on the base with the same error type (the exception class the JUnit
failure message starts with). Writes paired.txt with each test's outcome on both sides; a test failing on both is
reported as failing on both, never as passed. Usage: paired_gate.py BASE_DIR HEAD_DIR OUT_DIR NODEID... [-- ARGS]"""

import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def _error_type(element: ET.Element) -> str:
    """The exception class of a JUnit failure: pytest records a bare ``assert`` by its expression, not its class."""
    head = (element.get("message", "") or "").split(":", 1)[0].strip()
    if head.startswith("assert ") or head == "assert":
        return "AssertionError"
    return head if head and " " not in head else element.tag


def outcomes(junit: Path) -> dict[str, str]:
    """nodeid -> 'passed', 'skipped' or the failing exception's type, from a JUnit record of explicit node ids."""
    found = {}
    for case in ET.parse(junit).iter("testcase"):
        path = case.get("classname", "").replace(".", "/") + ".py"
        nodeid = f"{path}::{case.get('name', '')}"
        bad = [child for child in case if child.tag in ("failure", "error")]
        if bad:
            found[nodeid] = "fail " + _error_type(bad[0])
        elif any(child.tag == "skipped" for child in case):
            found[nodeid] = "skipped"
        else:
            found[nodeid] = "passed"
    return found


def run_side(checkout: str, out: Path, nodeids: list[str], extra: list[str]) -> dict[str, str]:
    junit = out / f"junit-{Path(checkout).name}.xml"
    env = {**os.environ, "PYTHONPATH": checkout}
    cmd = ["pytest", "-p", "no:cacheprovider", "-rfEs", "--durations=15", *extra, f"--junitxml={junit}", *nodeids]
    print(f"\n===== {checkout}: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=checkout, env=env)
    if not junit.exists():
        raise SystemExit(f"PAIRED FAIL: pytest in {checkout} wrote no JUnit record")
    return outcomes(junit)


def main() -> int:
    args = sys.argv[1:]
    extra = args[args.index("--") + 1 :] if "--" in args else []
    args = args[: args.index("--")] if "--" in args else args
    base_dir, head_dir, out, nodeids = args[0], args[1], Path(args[2]), args[3:]
    out.mkdir(parents=True, exist_ok=True)
    base = run_side(base_dir, out, nodeids, extra)
    head = run_side(head_dir, out, nodeids, extra)
    lines, stop = [], []
    for nodeid in sorted(set(base) | set(head)):
        b, h = base.get(nodeid, "not run"), head.get(nodeid, "not run")
        allowed = not h.startswith("fail") or h == b
        lines.append(f"{nodeid}\tbase: {b}\thead: {h}\t{'ok' if allowed else 'STOP'}")
        if not allowed or h == "not run":
            stop.append(nodeid)
    missing = [n for n in nodeids if not any(k.endswith(n.split("::", 1)[1]) for k in head)]
    stop += [f"{n} (not collected on the head)" for n in missing]
    (out / "paired.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("PAIRED FAIL: " + ", ".join(stop) if stop else "PAIRED PASS")
    return 1 if stop else 0


if __name__ == "__main__":
    raise SystemExit(main())
