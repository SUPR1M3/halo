# ruff: noqa: T201
"""Run 9's test gate for one head checkout: pytest over TARGET with a JUnit record, then one retry of each gloo test
that failed on an address already in use (the plugin port fix leaves the kernel's ephemeral range at 16000, so a
port the pool hands out can still be taken). Any other failure, or a retried test failing again, fails the gate.
Exit 0 only when every collected test passed or skipped. Usage: test_gate.py TARGETS OUT_DIR [pytest args...], with
TARGETS one test path or several, comma-separated."""

import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ADDRESS_IN_USE = re.compile(r"address already in use|EADDRINUSE|errno 98", re.IGNORECASE)


def _nodeid(classname: str, name: str) -> str:
    """The pytest node id of a JUnit testcase: ``classname`` is the module's dotted path, then any test classes."""
    parts = classname.split(".")
    for cut in range(len(parts), 0, -1):
        path = "/".join(parts[:cut]) + ".py"
        if Path(path).is_file():
            return "::".join([path, *parts[cut:], name])
    return f"{classname}::{name}"


def failures(junit: Path) -> dict[str, str]:
    """nodeid -> failure text, for every testcase with a failure or error."""
    failed = {}
    for case in ET.parse(junit).iter("testcase"):
        bad = [child for child in case if child.tag in ("failure", "error")]
        if not bad:
            continue
        failed[_nodeid(case.get("classname", ""), case.get("name", ""))] = "\n".join(
            f"{child.get('message', '')}\n{child.text or ''}" for child in bad
        )
    return failed


def counts(junit: Path) -> dict[str, int]:
    totals = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
    for suite in ET.parse(junit).iter("testsuite"):
        for key in totals:
            totals[key] += int(suite.get(key, 0))
    return totals


def gloo_files(targets: list[str]) -> set[str]:
    found = subprocess.run(["grep", "-rl", "run_gloo_ranks", *targets], capture_output=True, text=True).stdout
    return {line.strip() for line in found.splitlines() if line.strip()}


def main() -> int:
    targets, out, extra = [t for t in sys.argv[1].split(",") if t], Path(sys.argv[2]), sys.argv[3:]
    out.mkdir(parents=True, exist_ok=True)
    junit = out / "junit.xml"
    base = ["pytest", "-p", "no:cacheprovider", "-rfEs", "--durations=15", *extra]
    rc = subprocess.run([*base, f"--junitxml={junit}", *targets]).returncode
    if not junit.exists():
        print(f"GATE FAIL: pytest exited {rc} without a JUnit record")
        return 1
    print("first pass:", counts(junit))
    failed = failures(junit)
    gloo = gloo_files(targets)
    retry = [
        nodeid for nodeid, text in failed.items() if nodeid.split("::")[0] in gloo and ADDRESS_IN_USE.search(text)
    ]
    hard = sorted(set(failed) - set(retry))
    still = []
    for nodeid in retry:
        print(f"retry once (address in use): {nodeid}")
        again = out / f"retry-{len(still)}-{abs(hash(nodeid))}.xml"
        subprocess.run([*[a for a in base if not a.startswith("-n")], f"--junitxml={again}", nodeid])
        if not again.exists() or failures(again):
            still.append(nodeid)
    summary = {
        "first_pass": counts(junit),
        "retried": retry,
        "retried_failed_again": still,
        "failed_not_retried": hard,
    }
    (out / "gate.txt").write_text("\n".join(f"{k}: {v}" for k, v in summary.items()) + "\n")
    for k, v in summary.items():
        print(f"{k}: {v}")
    for nodeid in hard + still:
        print(f"\n--- {nodeid}\n{failed.get(nodeid, '')[-3000:]}")
    if rc not in (0, 1):
        print(f"GATE FAIL: pytest exit code {rc} (interrupted, internal error or no tests collected)")
        return 1
    ok = not hard and not still
    print("GATE PASS" if ok else "GATE FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
