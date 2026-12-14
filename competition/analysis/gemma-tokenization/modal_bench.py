# ruff: noqa: T201
"""Run Gemma 4's CPU reference rows (base vs head), then ruff and the touched CPU tests, on a CPU-only Modal container
from the public Halo image. The checkout travels as a git bundle so compare.py can `git archive` the base commit.
Every step's output streams live and lands on the Volume as it finishes, so a detached run keeps its results if the
launching machine disconnects, and a rerun (Modal reruns a preempted function) skips the steps status.txt records as
passed. The job is deployed and spawned, so no client stays attached: a blocking call from `modal run`, even with
--detach, was cancelled when the launching Mac slept. Usage:
  git bundle create /tmp/halo.bundle <branch>
  HALO_BUNDLE=/tmp/halo.bundle modal deploy modal_bench.py
  HALO_BUNDLE=/tmp/halo.bundle python modal_bench.py --branch <branch> --base <sha> --run-id <id>   # prints the call id
  modal volume get halo-gemma-bench /<id> ./<id>; modal app stop halo-gemma-tokenization-bench"""

import argparse
import os
import shlex
import subprocess
from pathlib import Path

import modal

ROWS = ("gemma4-26b-a4b-tokenization-cpu16", "gemma4-26b-a4b-data-processing-cpu16")
GEMMA = "google/gemma-4-26B-A4B-it"
# The release tokenizers the gate's text-map tests load from the HF cache (they skip one that is not there).
TEST_TOKENIZERS = ("Qwen/Qwen3-0.6B", "unsloth/gpt-oss-20b-BF16")
# The new test files, the existing ones that call the changed functions, and the two conventions the new files and
# module must meet (file shape, import layering).
TEST_FILES = (
    "tests/cpu/data/test_arrow_rejection_filter.py",
    "tests/cpu/data/test_map_callable_pickler.py",
    "tests/cpu/data/test_map_callable_pickling.py",
    "tests/cpu/data/test_balanced_map.py",
    "tests/cpu/data/test_fused_rejection.py",
    "tests/cpu/data/test_rejection_sentinels.py",
    "tests/cpu/data/test_preprocessing.py",
    "tests/cpu/conventions/test_test_conventions.py",
    "tests/cpu/conventions/test_import_layering.py",
)
TEST_TIMEOUT_S = 900
GATE_TIMEOUT_S = 3000
HERE = "/work/halo/competition/analysis/gemma-tokenization"
PORT_RANGE = Path("/proc/sys/net/ipv4/ip_local_port_range")
# tests/common/ports.py's pool runs from 20000 to the kernel's ephemeral floor.
PORT_POOL_FLOOR = 20000
PORT_PLUGIN = """import importlib


def pytest_configure(config):
    ports = importlib.import_module("tests.common.ports")
    ports.ephemeral_floor = lambda: 32768
"""
ENV = "export HF_HOME=/tmp/hf HF_DATASETS_CACHE=/tmp/hf/datasets HALO_DATA_ROOT=/tmp/halo; cd /work/halo"

app = modal.App("halo-gemma-tokenization-bench")
volume = modal.Volume.from_name("halo-gemma-bench", create_if_missing=True, version=2)
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])
# The container imports this module again, without the local environment: only the launching side names the bundle.
if modal.is_local():
    image = image.add_local_file(os.environ["HALO_BUNDLE"], "/bundle/halo.bundle")


def checkout(ref: str, bundle: str = "/bundle/halo.bundle", work: str = "/work") -> str:
    """A separate clone of the bundle at ``ref``, made once."""
    path = f"{work}/at-{ref}"
    if not Path(path).exists():
        subprocess.run(["git", "clone", "-q", bundle, path], check=True)
        subprocess.run(["git", "-C", path, "checkout", "-q", ref], check=True)
    return path


def preflight(runs: list[tuple[str, ...]], main_dir: str, **checkout_kwargs) -> list[str]:
    """Each run's (label, row, base, head) as the job will measure it, with its head checkout; raises before any
    launch if a head checkout is not at its expected commit or is not clean."""
    lines = []
    for label, row, run_base, *head_ref in runs:
        head_dir = checkout(head_ref[0], **checkout_kwargs) if head_ref else main_dir
        at = subprocess.run(["git", "-C", head_dir, "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        at = at.stdout.strip()
        dirty = subprocess.run(["git", "-C", head_dir, "status", "--porcelain"], capture_output=True, text=True)
        dirty = dirty.stdout.strip()
        head = head_ref[0] if head_ref else "checkout"
        lines.append(f"{label} row={row} base={run_base} head={head} dir={head_dir} HEAD={at[:12]} clean={not dirty}")
        if head_ref and not at.startswith(head_ref[0]):
            raise RuntimeError(f"preflight: {label}'s checkout {head_dir} is at {at}, not {head_ref[0]}")
        if dirty:
            raise RuntimeError(f"preflight: {label}'s checkout {head_dir} is not clean:\n{dirty}")
    return lines


def _passed(out: Path) -> set[str]:
    """The steps an earlier run of this ``run_id`` recorded as passed."""
    status = out / "status.txt"
    if not status.exists():
        return set()
    return {
        name for name, result in (line.split("\t") for line in status.read_text().splitlines()) if result == "exit 0"
    }


def _step(out: Path, name: str, cmd: str, passed: set[str] | None = None) -> int:
    """Run ``cmd`` with its output streamed live and teed to ``out/<name>.log``; commit the Volume after it. A step in
    ``passed`` is skipped."""
    if passed is not None and name in passed:
        print(f"\n===== {name}: passed in an earlier run, skipped", flush=True)
        return 0
    print(f"\n===== {name}: $ {cmd}", flush=True)
    log = out / f"{name}.log"
    rc = subprocess.run(["bash", "-lc", f"set -o pipefail; ( {cmd} ) 2>&1 | tee {log}"]).returncode
    with (out / "status.txt").open("a") as record:
        record.write(f"{name}\texit {rc}\n")
    volume.commit()
    return rc


def fix_ports(out: Path) -> str:
    """Make tests/common/ports.py's pool usable: ``sysctl`` when the sandbox allows it, else a pytest plugin in /tmp
    that reports a floor of 32768 (the kernel's range stays as it is). Returns which fix holds; logged to ports.log."""
    before = PORT_RANGE.read_text().split()
    lines = [f"range before: {' '.join(before)}"]
    if int(before[0]) >= PORT_POOL_FLOOR:
        how = "none needed"
    else:
        tried = subprocess.run(
            ["sysctl", "-w", "net.ipv4.ip_local_port_range=32768 60999"], capture_output=True, text=True
        )
        after = PORT_RANGE.read_text().split()
        lines += [
            f"sysctl exit {tried.returncode}: {(tried.stdout + tried.stderr).strip()}",
            f"range after: {' '.join(after)}",
        ]
        if int(after[0]) >= PORT_POOL_FLOOR:
            how = "sysctl"
        else:
            Path("/tmp/portfix").mkdir(exist_ok=True)
            Path("/tmp/portfix/halo_port_floor.py").write_text(PORT_PLUGIN)
            how = "plugin"
    lines.append(f"PORT FIX: {how}")
    (out / "ports.log").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return how


# 32 physical cores = 64 vCPUs, so 16 pinned workers never share a core with the driver.
@app.function(image=image, cpu=32.0, memory=65536, timeout=4 * 3600, volumes={"/vol": volume})
def bench(
    branch: str,
    base: str,
    repeats: int,
    run_id: str,
    rows=ROWS,
    tests=TEST_FILES,
    fingerprints: bool = False,
    runs: list[tuple[str, ...]] | None = None,
    traces: bool = False,
    ref_tests: list[tuple[str, str]] | None = None,
    gate: str | None = None,
    probe_ref: str | None = None,
    gate_args: str = "",
    paired: str = "",
    gate_refs: str = "",
    seed_hub: bool = False,
    gate_timeout: int = GATE_TIMEOUT_S,
) -> dict:
    """``runs``: (label, row, base commit) triples measured against the checkout, in order; by default each of
    ``rows`` against ``base``, labelled by its row. A fourth element names another commit to measure as the head,
    checked out in its own worktree. ``ref_tests``: (commit, test path) pairs run in that commit's worktree. ``traces``: the usage map instead, trace_stage.py on 16 workers
    pinned to CPUs 0-15 for stock and for this checkout's changes, then py-spy over one kit launch (allowed to fail)."""
    out = Path("/vol") / run_id
    out.mkdir(parents=True, exist_ok=True)
    volume.reload()
    passed = _passed(out)
    status = {}
    # The checkout and host facts live in this container only: always redone.
    status["clone"] = _step(
        out,
        "clone",
        f"git clone -q -b {branch} /bundle/halo.bundle /work/halo && cd /work/halo && git log --oneline -1",
    )
    status["host"] = _step(
        out,
        "host",
        "nproc; python -c 'import os; print(\"affinity\", sorted(os.sched_getaffinity(0)))'; "
        "cat /sys/fs/cgroup/cpu.max 2>&1; free -g; df -h /tmp",
    )
    if traces:
        status["trace data"] = _step(
            out, "trace_data", f"{ENV}; python competition/analysis/gemma-tokenization/fetch.py /tmp/data", passed
        )
        for variant in ("stock", "arrow+cpickle"):
            name = "trace_" + variant.replace("+", "_")
            status[name] = _step(
                out,
                name,
                f"{ENV}; PIN=$(command -v taskset >/dev/null && echo taskset -c 0-15); echo pin: $PIN; rm -rf /tmp/{name} && "
                f"$PIN python competition/analysis/usage-map/trace_stage.py "
                f"/tmp/data {variant} 16 /tmp/{name} && mkdir -p {out}/{name} && cp -r /tmp/{name}/. {out}/{name}/",
                passed,
            )
        _step(
            out,
            "pyspy",
            f"{ENV}; timeout 900 py-spy record --subprocesses --rate 50 --format speedscope -o /tmp/pyspy.json -- "
            f"python scripts/benchmarks/reference/compare.py measure {ROWS[0]} --root /tmp/pyspy-root; "
            f"cp /tmp/pyspy.json {out}/pyspy.json",
            passed,
        )

    resolved = runs or [(row, row, base) for row in rows]
    lines = preflight(resolved, "/work/halo")
    (out / "preflight.log").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    volume.commit()

    heads_ok: dict[str, bool] = {}
    if gate:
        how = fix_ports(out)
        plugin = "-p halo_port_floor" if how == "plugin" else ""
        # seed_hub: every Hub file the CPU tier reads (tests.common.hub_seed), and a miss fails its test, not skips.
        seed = f"{ENV}; set -e; cd {checkout(resolved[-1][3])} && HF_HUB_DISABLE_PROGRESS_BARS=1 python -m tests.common.hub_seed"
        gate_env = "export HALO_TEST_REQUIRE_HUB_CACHE=1; " if seed_hub else ""
        _step(
            out,
            "hf_download",
            seed
            if seed_hub
            else f"{ENV}; set -e; hf download {GEMMA} tokenizer.json tokenizer_config.json config.json chat_template.jinja; "
            + "; ".join(
                f"hf download {repo} tokenizer.json tokenizer_config.json config.json" for repo in TEST_TOKENIZERS
            ),
        )
        # A chain of heads, each one commit on the last, may gate only its final head: the others are its prefixes.
        gated = [ref for ref in gate_refs.split(",") if ref] or list(
            dict.fromkeys(r[3] for r in resolved if len(r) > 3)
        )
        for ref in gated:
            head_dir = checkout(ref)
            ruff = _step(
                out,
                f"ruff_at_{ref}",
                f"{ENV} && cd {head_dir} && ruff --version && ruff check --no-cache . && "
                "ruff format --no-cache --check halo tests",
                passed,
            )
            tests = _step(
                out,
                f"gate_at_{ref}",
                f"{ENV} && {gate_env}cd {head_dir} && export PYTHONPATH={head_dir}:/tmp/portfix && "
                "N=$(python -c 'import xdist' 2>/dev/null && echo '-n8'); echo xdist: ${N:-none}; "
                f"timeout {gate_timeout} python {HERE}/test_gate.py {shlex.quote(gate)} {out}/gate_{ref} $N {plugin} {gate_args}",
                passed,
            )
            heads_ok[ref] = ruff == 0 and tests == 0
            if paired:
                # Known environment failures: run serially on the run's base and on this head; the head may fail one
                # only as the base does.
                base_ref = next(run[2] for run in resolved if len(run) > 3 and run[3] == ref)
                nodeids = " ".join(shlex.quote(nodeid) for nodeid in paired.split(",") if nodeid)
                pair = _step(
                    out,
                    f"paired_at_{ref}",
                    f"{ENV} && timeout {GATE_TIMEOUT_S} python {HERE}/paired_gate.py {checkout(base_ref)} {head_dir} "
                    f"{out}/paired_{ref} {nodeids} -- {gate_args}",
                    passed,
                )
                heads_ok[ref] = heads_ok[ref] and pair == 0
            status[f"gate {ref}"] = 0 if heads_ok[ref] else 1
        (out / "gates.log").write_text(
            f"port fix: {how}\n" + "".join(f"{ref}: {'PASS' if ok else 'FAIL'}\n" for ref, ok in heads_ok.items())
        )
        volume.commit()
    if probe_ref:
        probe_dir = checkout(probe_ref)
        status["thread probe"] = _step(
            out,
            "thread_probe",
            f"{ENV} && python {HERE}/fetch.py /tmp/probe-data && cd {probe_dir} && export PYTHONPATH={probe_dir} && "
            f"TOKENIZERS_PARALLELISM=true python {HERE}/thread_probe.py /tmp/probe-data {out}/probe_control.json "
            f"--control && cat {out}/probe_control.json && echo image TOKENIZERS_PARALLELISM=$TOKENIZERS_PARALLELISM && "
            f"python {HERE}/thread_probe.py /tmp/probe-data {out}/thread_probe.json",
            passed,
        )

    for label, row, run_base, *head_ref in resolved:
        # With --gate-refs a failed gate stops every point of the chain, not only the gated head's.
        if head_ref and (not heads_ok.get(head_ref[0], True) or (gate_refs and not all(heads_ok.values()))):
            print(f"\n===== {label}: head {head_ref[0]} failed its gate, not measured", flush=True)
            status[f"run {label}"] = "not measured (gate)"
            continue
        root = f"/tmp/ref-{label}"
        kept = out / "results" / label
        head_dir = checkout(head_ref[0]) if head_ref else "/work/halo"
        # The results without the per-launch caches and sample copies: the report reads only result.json, off the Volume.
        status[f"run {label}"] = _step(
            out,
            f"compare_run_{label}",
            f"{ENV} && cd {shlex.quote(head_dir)} && python scripts/benchmarks/reference/compare.py run "
            f"{shlex.quote(row)} --base {shlex.quote(run_base)} --repeats {repeats} --root {root} && "
            "python -c 'import shutil; shutil.copytree("
            f'"{root}/results/{row}", "{kept}", dirs_exist_ok=True, '
            f'ignore=shutil.ignore_patterns("datasets-cache", "home", "input"))\'',
            passed,
        )
        status[f"report {label}"] = _step(
            out,
            f"compare_report_{label}",
            f"{ENV}; python scripts/benchmarks/reference/compare.py report {kept}",
            passed,
        )
    status["ruff"] = _step(
        out, "ruff", f"{ENV}; ruff --version && ruff check . && ruff format --check halo tests", passed
    )
    _step(
        out,
        "hf_download",
        f"{ENV}; hf download {GEMMA} tokenizer.json tokenizer_config.json config.json chat_template.jinja",
    )
    if fingerprints:
        # Whether the map's datasets fingerprint holds across two launches, on the base and on the head.
        script = "competition/analysis/gemma-tokenization/fingerprint_launches.py"
        status["fingerprint base"] = _step(
            out,
            "fingerprint_base",
            f"{ENV}; git worktree add -q /work/base {base} && cp {script} /tmp/ && cd /work/base && "
            "python /tmp/fingerprint_launches.py",
            passed,
        )
        status["fingerprint head"] = _step(out, "fingerprint_head", f"{ENV}; python {script}", passed)
    for ref, path in [("", path) for path in tests] + list(ref_tests or []):
        name = "pytest_" + Path(path).stem + (f"_at_{ref}" if ref else "")
        status[name] = _step(
            out,
            name,
            f"{ENV} && cd {checkout(ref) if ref else '/work/halo'} && "
            f"timeout {TEST_TIMEOUT_S} pytest -v -rs --durations=20 -p no:cacheprovider {path}",
            passed,
        )
    return status


def _parse_run(entry: str) -> tuple[str, ...]:
    """``label=row@base`` or ``label=row@base>head`` as (label, row, base) or (label, row, base, head)."""
    label, spec = entry.split("=", 1)
    row, refs = spec.split("@", 1)
    return (label, row, *refs.split(">", 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--branch", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--rows", default=",".join(ROWS), help="comma-separated reference rows")
    parser.add_argument("--tests", default=",".join(TEST_FILES), help="comma-separated test paths")
    parser.add_argument("--fingerprints", action="store_true", help="the two-launch fingerprint check, base and head")
    parser.add_argument(
        "--runs", default="", help="comma-separated label=row@base or label=row@base>head; overrides --rows"
    )
    parser.add_argument("--traces", action="store_true", help="the usage-map traces")
    parser.add_argument("--ref-tests", default="", help="comma-separated commit:test_path pairs, run at that commit")
    parser.add_argument(
        "--gate", default="", help="comma-separated test paths every run head must pass before any launch"
    )
    parser.add_argument("--probe-ref", default="", help="commit to run thread_probe.py in")
    parser.add_argument("--gate-args", default="", help="extra pytest arguments for the gate, e.g. '-m cpu'")
    parser.add_argument(
        "--paired", default="", help="comma-separated node ids run serially on base and head; see paired_gate.py"
    )
    parser.add_argument("--gate-refs", default="", help="comma-separated heads to gate; by default every run head")
    parser.add_argument("--seed-hub", action="store_true", help="seed the Hub cache; a missing repo fails its test")
    parser.add_argument("--gate-timeout", type=int, default=GATE_TIMEOUT_S)
    args = parser.parse_args()
    call = modal.Function.from_name(app.name, "bench").spawn(
        args.branch,
        args.base,
        args.repeats,
        args.run_id,
        [row for row in args.rows.split(",") if row],
        [test for test in args.tests.split(",") if test],
        args.fingerprints,
        [_parse_run(entry) for entry in args.runs.split(",") if entry] or None,
        args.traces,
        [tuple(entry.split(":", 1)) for entry in args.ref_tests.split(",") if entry],
        args.gate or None,
        args.probe_ref or None,
        args.gate_args,
        args.paired,
        args.gate_refs,
        args.seed_hub,
        args.gate_timeout,
    )
    print(call.object_id)
