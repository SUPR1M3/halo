# ruff: noqa: T201
"""Gemma 4 26B-A4B SFT on Modal GPUs, from the public Halo Blackwell image: the model weights are downloaded once to a
Volume, the kit builds the row's data there on a CPU container, and the GPU container copies the weights to its local
disk and runs, per point, plain `compare.py measure` launches (real launch and step times) and one profiled launch
(profile_launch.py: torch.profiler on every rank). A CPU container then reads the traces (trace_busy.py, TraceLens).
Every step's output lands on the Volume as it finishes, and a rerun (Modal reruns a preempted function) skips the
steps status.txt records as passed. The checkout travels as a git bundle. Usage:
  git bundle create /tmp/sft.bundle <branch> [<ref>]
  HALO_BUNDLE=/tmp/sft.bundle modal deploy modal_sft.py
  HALO_BUNDLE=/tmp/sft.bundle python modal_sft.py --branch <branch> --ref <commit> --run-id <id> --points 2048x1,8192x1
  modal volume get halo-gemma-sft /<id> ./<id>; modal app stop halo-gemma-sft"""

import argparse
import os
import shlex
import shutil
import subprocess
from pathlib import Path

import modal

ROW = "gemma4-26b-a4b-sft-ep2"
MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
GPU = "B200:2"
HERE = "/work/halo/competition/analysis/gemma-sft"
VOLUME_HF = "/vol/hf"
LOCAL_HF = "/tmp/hf"
# A screening job's ceiling: about $13.30 on B200:2 (4 points x 3 repeats a side, Suraj 2026-12-08).
SCREEN_TIMEOUT_S = 2700
# The full-row final run's ceiling: about $53 on B200:2 (Suraj 2026-12-08).
FINAL_TIMEOUT_S = 10800
# The point of the manifest's run.command, measured once cold for run.minutes.
MANIFEST_POINT = "8192x1"
# The release tokenizers the data tests' text-map cases load from the HF cache (they skip one that is not there).
TEST_TOKENIZERS = ("Qwen/Qwen3-0.6B", "unsloth/gpt-oss-20b-BF16")
# The paths, relative to a tree's root, that the launching side checks before any spawn (:func:`_preflight`).
HERE_IN_TREE = "competition/analysis/gemma-sft"
ROW_PATHS = (
    "scripts/benchmarks/reference/compare.py",
    "scripts/benchmarks/reference/rows.yaml",
    f"scripts/benchmarks/reference/configs/{ROW}.yaml",
    "scripts/benchmarks/gemma4_sft/halo/gemma4-ep2.yaml",
    "scripts/training/sft.py",
)
PORT_RANGE = Path("/proc/sys/net/ipv4/ip_local_port_range")
# tests/common/ports.py's pool runs from 20000 to the kernel's ephemeral floor; a CPU container may refuse sysctl.
PORT_POOL_FLOOR = 20000
PORT_PLUGIN = """import importlib


def pytest_configure(config):
    ports = importlib.import_module("tests.common.ports")
    ports.ephemeral_floor = lambda: 32768
"""
KIT_ROOT = "/vol/root"

app = modal.App("halo-gemma-sft")
volume = modal.Volume.from_name("halo-gemma-sft", create_if_missing=True, version=2)
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0").entrypoint([])
# The container imports this module again, without the local environment: only the launching side names the bundle.
if modal.is_local():
    image = image.add_local_file(os.environ["HALO_BUNDLE"], "/bundle/halo.bundle")


def _passed(out: Path) -> set[str]:
    status = out / "status.txt"
    if not status.exists():
        return set()
    return {
        name for name, result in (line.split("\t") for line in status.read_text().splitlines()) if result == "exit 0"
    }


def _step(out: Path, name: str, cmd: str, passed: set[str] | None = None) -> int:
    """Run ``cmd`` with its output teed to ``out/<name>.log``; record and commit. A step in ``passed`` is skipped."""
    if passed is not None and name in passed:
        print(f"\n===== {name}: passed in an earlier run, skipped", flush=True)
        return 0
    print(f"\n===== {name}: $ {cmd}", flush=True)
    rc = subprocess.run(["bash", "-lc", f"set -o pipefail; ( {cmd} ) 2>&1 | tee {out / name}.log"]).returncode
    with (out / "status.txt").open("a") as record:
        record.write(f"{name}\texit {rc}\n")
    volume.commit()
    return rc


def _fresh_clone(branch: str) -> None:
    """The branch at /work/halo from this deployment's bundle: a warm container may hold an older clone."""
    shutil.rmtree("/work/halo", ignore_errors=True)
    subprocess.run(["git", "clone", "-q", "-b", branch, "/bundle/halo.bundle", "/work/halo"], check=True)


def _checkout(branch: str, ref: str) -> str:
    """The branch at /work/halo (this folder's scripts) and ``ref`` in its own worktree (the tree measured)."""
    _fresh_clone(branch)
    tree = f"/work/at-{ref}"
    shutil.rmtree(tree, ignore_errors=True)
    subprocess.run(["git", "-C", "/work/halo", "worktree", "add", "-q", "--detach", tree, ref], check=True)
    return tree


@app.function(image=image, cpu=8.0, memory=32768, timeout=2 * 3600, volumes={"/vol": volume})
def prep(run_id: str, branch: str, ref: str, seqs: list[int], profile_args: tuple | None = None) -> dict:
    """The model weights at their pinned revision on the Volume (once), and the row's data at ``seqs`` built by the
    kit of ``ref`` under the Volume's kit root; then, with ``profile_args``, :func:`profile` spawned on the GPUs, so
    nothing on the launching side stays attached."""
    out = Path("/vol") / run_id / "prep"
    out.mkdir(parents=True, exist_ok=True)
    volume.reload()
    passed = _passed(out)
    tree = _checkout(branch, ref)
    status = {}
    status["weights"] = _step(
        out,
        "weights",
        f"HF_HOME={VOLUME_HF} python -c "
        + shlex.quote(
            f"from huggingface_hub import snapshot_download; print(snapshot_download({MODEL!r}, revision={REVISION!r}))"
        )
        + f" && du -sh {VOLUME_HF}",
        passed,
    )
    seq_args = " ".join(f"--seq {seq}" for seq in seqs)
    status["data"] = _step(
        out,
        "data",
        f"cd {tree} && HF_HOME={VOLUME_HF} python scripts/benchmarks/reference/compare.py data {ROW} "
        f"--root {KIT_ROOT} {seq_args}",
        passed,
    )
    if profile_args is not None and all(rc == 0 for rc in status.values()):
        print("profile:", profile.spawn(run_id, branch, ref, *profile_args).object_id, flush=True)
    return status


@app.function(image=image, gpu=GPU, cpu=16.0, memory=262144, timeout=2 * 3600, volumes={"/vol": volume})
def profile(run_id: str, branch: str, ref: str, points: list[str], plain: int, fallback: str) -> dict:
    """Per point: ``plain`` measure launches, then one profiled launch. A point that does not fit is replaced by
    ``fallback`` once. Launch directories live on local disk and are copied to the Volume after each step."""
    out = Path("/vol") / run_id
    out.mkdir(parents=True, exist_ok=True)
    volume.reload()
    passed = _passed(out)
    tree = _checkout(branch, ref)
    env = f"export HF_HOME={LOCAL_HF} HF_HUB_OFFLINE=1 HALO_DATA_ROOT=/tmp/halo; cd {tree}"
    status = {}
    # Host facts and the local weights copy are redone in every container.
    status["host"] = _step(
        out,
        "host",
        "nvidia-smi; nvidia-smi --query-gpu=name,memory.total,clocks.max.sm,power.limit --format=csv; nproc; free -g; "
        f"df -h /tmp; git -C {tree} log --oneline -1",
    )
    status["weights_local"] = _step(
        out, "weights_local", f"mkdir -p {LOCAL_HF} && cp -a {VOLUME_HF}/. {LOCAL_HF}/ && du -sh {LOCAL_HF}"
    )
    # The kit's launcher takes its master port from tests/common/ports.py, whose pool (20000 up to the kernel's
    # ephemeral floor) is empty under Modal's 16000 floor: the Linux default range, as in modal_bench.py.
    status["ports"] = _step(
        out,
        "ports",
        "sysctl -w net.ipv4.ip_local_port_range='32768 60999' && cat /proc/sys/net/ipv4/ip_local_port_range",
    )
    if status["weights_local"] != 0 or status["ports"] != 0:
        return status
    queue = list(points)
    while queue:
        point = queue.pop(0)
        failed = None
        for k in range(1, plain + 1):
            name = f"measure_{point}_{k}"
            local = f"/tmp/runs/{name}"
            status[name] = _step(
                out,
                name,
                f"{env} && python scripts/benchmarks/reference/compare.py measure {ROW} --point {point} "
                f"--root {KIT_ROOT} --out {local}; rc=$?; mkdir -p {out}/{name} && "
                f"cp {local}/*.json {local}/launch.log {local}/config.yaml {out}/{name}/ 2>/dev/null; exit $rc",
                passed,
            )
            if status[name] != 0:
                failed = name
                break
        if failed is not None:
            if (
                "does not fit" in (out / f"{failed}.log").read_text(errors="replace")
                and fallback not in queue + points
            ):
                print(f"===== {point} does not fit: {fallback} instead", flush=True)
                queue.append(fallback)
            continue
        name = f"profile_{point}"
        local = f"/tmp/runs/{name}"
        status[name] = _step(
            out,
            name,
            f"{env} && python {HERE}/profile_launch.py {ROW} {point} {KIT_ROOT} {local}; rc=$?; "
            f"mkdir -p {out}/{name} && cp -r {local}/trace {local}/*.json {local}/launch.log {out}/{name}/ 2>/dev/null; "
            "exit $rc",
            passed,
        )
    analyze.spawn(run_id, branch)
    return status


def _gpu_setup(out: Path, tree: str) -> bool:
    """Host facts, the local weights copy and the port range, redone in every container; False when one failed."""
    _step(
        out,
        "host",
        "nvidia-smi; nvidia-smi --query-gpu=name,memory.total,clocks.max.sm,power.limit --format=csv; nproc; free -g; "
        f"df -h /tmp; git -C {tree} log --oneline -1",
    )
    copied = _step(
        out, "weights_local", f"mkdir -p {LOCAL_HF} && cp -a {VOLUME_HF}/. {LOCAL_HF}/ && du -sh {LOCAL_HF}"
    )
    ports = _step(
        out,
        "ports",
        "sysctl -w net.ipv4.ip_local_port_range='32768 60999' && cat /proc/sys/net/ipv4/ip_local_port_range",
    )
    return copied == 0 and ports == 0


def _port_fix(out: Path) -> str:
    """Make tests/common/ports.py's pool usable: ``sysctl`` where the sandbox allows it, else a pytest plugin in
    /tmp/portfix that reports a floor of 32768. Returns the pytest arguments the fix needs; logged to ports.log."""
    subprocess.run(["sysctl", "-w", "net.ipv4.ip_local_port_range=32768 60999"], capture_output=True)
    floor = int(PORT_RANGE.read_text().split()[0])
    args = ""
    if floor < PORT_POOL_FLOOR:
        Path("/tmp/portfix").mkdir(exist_ok=True)
        Path("/tmp/portfix/halo_port_floor.py").write_text(PORT_PLUGIN)
        args = "-p halo_port_floor"
    (out / "ports.log").write_text(f"floor {floor}, pytest args: {args or 'none'}\n")
    return args


@app.function(image=image, cpu=16.0, memory=65536, timeout=3600, volumes={"/vol": volume})
def cpu_gate(run_id: str, branch: str, ref: str, ruff_paths: str, cpu_tests: str, gpu_tests: str, final_base: str):
    """The CPU half of ``ref``'s gate, on a CPU container: ruff on ``ruff_paths`` and pytest -m cpu on ``cpu_tests``
    (the tokenizers of :data:`TEST_TOKENIZERS` in the HF cache first). When both pass, :func:`gate` runs the GPU test
    scripts of ``gpu_tests``, and spawns :func:`final` against ``final_base`` if they pass."""
    out = Path("/vol") / run_id
    out.mkdir(parents=True, exist_ok=True)
    volume.reload()
    tree = _checkout(branch, ref)
    plugin = _port_fix(out)
    fetch = "; ".join(
        f"snapshot_download({name!r}, allow_patterns=['*.json', '*.model', '*.txt', '*.jinja'])"
        for name in TEST_TOKENIZERS
    )
    status = {
        "gate_ruff": _step(
            out, "gate_ruff", f"cd {tree} && ruff check {ruff_paths} && ruff format --check {ruff_paths}"
        ),
        "tokenizers": _step(
            out,
            "tokenizers",
            "HF_HOME=/tmp/hf python -c " + shlex.quote(f"from huggingface_hub import snapshot_download; {fetch}"),
        ),
        "gate_cpu": _step(
            out,
            "gate_cpu",
            f"cd {tree} && export HF_HOME=/tmp/hf PYTHONPATH={tree}:/tmp/portfix && "
            f"python -m pytest -q -m cpu -p no:cacheprovider -rfEs --durations=15 {plugin} {cpu_tests}",
        ),
    }
    if all(rc == 0 for rc in status.values()):
        print("gpu gate:", gate.spawn(run_id, branch, ref, "", "", gpu_tests, final_base).object_id, flush=True)
    return status


@app.function(image=image, gpu="B200:1", cpu=8.0, memory=65536, timeout=3600, volumes={"/vol": volume})
def gate(
    run_id: str, branch: str, ref: str, ruff_paths: str, cpu_tests: str, gpu_tests: str, final_base: str = ""
) -> dict:
    """The correctness gate of ``ref`` on one GPU: ruff on ``ruff_paths``, pytest -m cpu on ``cpu_tests`` with CUDA
    hidden, as on a CPU host, and each GPU test script of ``gpu_tests`` (space-separated) under python. With
    ``final_base``, :func:`final` of ``ref`` against it is spawned when every step passed, and only then."""
    out = Path("/vol") / run_id
    out.mkdir(parents=True, exist_ok=True)
    volume.reload()
    tree = _checkout(branch, ref)
    status = {
        "ports": _step(
            out,
            "ports",
            "sysctl -w net.ipv4.ip_local_port_range='32768 60999' && cat /proc/sys/net/ipv4/ip_local_port_range",
        )
    }
    if ruff_paths:
        status["gate_ruff"] = _step(
            out, "gate_ruff", f"cd {tree} && ruff check {ruff_paths} && ruff format --check {ruff_paths}"
        )
    if cpu_tests:
        status["gate_cpu"] = _step(
            out,
            "gate_cpu",
            f"cd {tree} && CUDA_VISIBLE_DEVICES= python -m pytest -q -m cpu -p no:cacheprovider {cpu_tests}",
        )
    for test in gpu_tests.split():
        name = "gate_gpu_" + Path(test).stem
        status[name] = _step(out, name, f"cd {tree} && PYTHONPATH={tree} timeout 1800 python {test}")
    if final_base and all(rc == 0 for rc in status.values()):
        print("final:", final.spawn(f"{run_id}-final", branch, final_base, ref).object_id, flush=True)
    return status


@app.function(image=image, gpu=GPU, cpu=16.0, memory=262144, timeout=SCREEN_TIMEOUT_S, volumes={"/vol": volume})
def screen(run_id: str, branch: str, base: str, head: str, points: str, repeats: int) -> dict:
    """``head`` against ``base`` at ``points``, ``repeats`` launches a side: relaxed_repeats.py's preview at 1 or 2,
    the kit's own ``compare.py run`` restricted to ``points`` at 3 or more; its result directory on the Volume, then
    ``compare.py report`` of it."""
    out = Path("/vol") / run_id
    out.mkdir(parents=True, exist_ok=True)
    volume.reload()
    tree = _checkout(branch, head)
    if not _gpu_setup(out, tree):
        return {"setup": 1}
    # On the Volume, so the launches already measured survive a timeout.
    result = out / "preview"
    env = f"export HF_HOME={LOCAL_HF} HF_HUB_OFFLINE=1 HALO_DATA_ROOT=/tmp/halo; cd {tree}"
    runner = f"{HERE}/relaxed_repeats.py preview run" if repeats < 3 else "scripts/benchmarks/reference/compare.py run"
    rc = _step(
        out,
        "preview",
        f"{env} && python {runner} {ROW} --base {base} --repeats {repeats} "
        f"--points {points} --root {KIT_ROOT} --out {result}; rc=$?; "
        f"python scripts/benchmarks/reference/compare.py report {result} > {out}/report.txt 2>&1; exit $rc",
    )
    return {"preview": rc}


@app.function(image=image, gpu=GPU, cpu=16.0, memory=262144, timeout=FINAL_TIMEOUT_S, volumes={"/vol": volume})
def final(run_id: str, branch: str, base: str, head: str) -> dict:
    """The full row, ``head`` against ``base``: the kit's own ``compare.py run`` with its defaults (every point, 3
    repeats), then ``compare.py report``; then, for the manifest's run.minutes, the wall time of one
    ``compare.py measure`` at :data:`MANIFEST_POINT` from an empty scratch root and Hugging Face cache, the model
    download and the data build included."""
    out = Path("/vol") / run_id
    out.mkdir(parents=True, exist_ok=True)
    volume.reload()
    tree = _checkout(branch, head)
    if not _gpu_setup(out, tree):
        return {"setup": 1}
    result = out / "result"
    status = {
        "final": _step(
            out,
            "final",
            f"export HF_HOME={LOCAL_HF} HF_HUB_OFFLINE=1 HALO_DATA_ROOT=/tmp/halo; cd {tree} && "
            f"python scripts/benchmarks/reference/compare.py run {ROW} --base {base} --root {KIT_ROOT} --out {result}; "
            f"rc=$?; python scripts/benchmarks/reference/compare.py report {result} > {out}/report.txt 2>&1; exit $rc",
        )
    }
    cold = "/tmp/cold"
    status["cold_measure"] = _step(
        out,
        "cold_measure",
        f"rm -rf {cold} && mkdir -p {cold} && export HF_HOME={cold}/hf HALO_DATA_ROOT={cold}/root && "
        f"unset HF_HUB_OFFLINE HF_TOKEN; cd {tree} && start=$(date +%s) && "
        f"python scripts/benchmarks/reference/compare.py measure {ROW} --point {MANIFEST_POINT}; rc=$?; "
        f'echo "cold wall seconds: $(( $(date +%s) - start )) exit $rc"; exit $rc',
    )
    return status


@app.function(image=image, cpu=8.0, memory=65536, timeout=3600, volumes={"/vol": volume})
def analyze(run_id: str, branch: str) -> dict:
    """trace_busy.py and TraceLens over each profiled point's traces (TraceLens allowed to fail)."""
    out = Path("/vol") / run_id
    volume.reload()
    _fresh_clone(branch)
    status = {}
    for profiled in sorted(out.glob("profile_*/trace")):
        label = profiled.parent.name
        status[f"busy_{label}"] = _step(
            out,
            f"busy_{label}",
            f"python {HERE}/trace_busy.py {shlex.quote(str(profiled))} --json {profiled.parent}/busy.json",
        )
        status[f"tracelens_{label}"] = _step(
            out,
            f"tracelens_{label}",
            f"cd /work/halo && timeout 1500 python scripts/profiling/trace_report.py {shlex.quote(str(profiled))}",
        )
    return status


@app.function(image=image, cpu=4.0, memory=98304, timeout=3600, volumes={"/vol": volume})
def phases(run_id: str, branch: str) -> dict:
    """trace_phases.py over every rank trace of each profiled point, one trace at a time."""
    out = Path("/vol") / run_id
    volume.reload()
    _fresh_clone(branch)
    status = {}
    for trace in sorted(out.glob("profile_*/trace/*rank*.trace.json*")):
        label = f"phases_{trace.parent.parent.name}_{trace.name.split('.')[0].split('-')[-1]}"
        status[label] = _step(
            out,
            label,
            f"python {HERE}/trace_phases.py {shlex.quote(str(trace))} --json {trace.parent.parent}/{label}.json",
        )
    return status


@app.function(image=image, cpu=4.0, memory=98304, timeout=3600, volumes={"/vol": volume})
def cpu_cmd(run_id: str, branch: str, name: str, cmd: str) -> int:
    """``cmd`` from this folder, its output in ``<run_id>/<name>.log``: a query over the run's traces."""
    out = Path("/vol") / run_id
    volume.reload()
    _fresh_clone(branch)
    return _step(out, name, f"cd {HERE} && {cmd}")


@app.function(image=image, gpu="B200:1", cpu=8.0, memory=65536, timeout=1800, volumes={"/vol": volume})
def gpu_cmd(run_id: str, branch: str, ref: str, name: str, cmd: str) -> int:
    """``cmd`` on one GPU from the root of ``ref``'s tree, this folder at ``$HERE``; output in ``<run_id>/<name>.log``."""
    out = Path("/vol") / run_id
    out.mkdir(parents=True, exist_ok=True)
    volume.reload()
    tree = _checkout(branch, ref)
    return _step(out, name, f"export HERE={HERE} PYTHONPATH={tree}; cd {tree} && {cmd}")


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], capture_output=True, text=True)


def _preflight(branch: str, needs: dict[str, list[str]]) -> None:
    """Refuse to spawn unless ``branch`` is in the bundle and each commit of ``needs`` (the branch name itself, or a
    commit reachable from a bundled head) holds every path listed for it (``git cat-file -e <commit>:<path>``)."""
    listed = _git("bundle", "list-heads", os.environ["HALO_BUNDLE"])
    if listed.returncode != 0:
        raise SystemExit(f"preflight: cannot read the bundle: {listed.stderr.strip()}")
    heads = dict(reversed(line.split(" ", 1)) for line in listed.stdout.splitlines())
    if f"refs/heads/{branch}" not in heads:
        raise SystemExit(f"preflight: the bundle does not hold branch {branch}; rebuild it with git bundle create")
    problems = []
    for name, paths in needs.items():
        if name == branch:
            commit = heads[f"refs/heads/{branch}"]
        else:
            resolved = _git("rev-parse", "--verify", "--quiet", f"{name}^{{commit}}")
            commit = resolved.stdout.strip()
            if not commit:
                problems.append(f"{name}: not a commit here")
                continue
            if not any(_git("merge-base", "--is-ancestor", commit, head).returncode == 0 for head in heads.values()):
                problems.append(f"{name} ({commit[:12]}): reachable from no bundled head")
                continue
        problems += [
            f"{name}:{path} is missing" for path in paths if _git("cat-file", "-e", f"{commit}:{path}").returncode != 0
        ]
        print(f"preflight: {name} ({commit[:12]}): {len(paths)} paths checked", flush=True)
    if problems:
        raise SystemExit("preflight refused the spawn:\n  " + "\n  ".join(problems))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--branch", required=True, help="the branch holding this folder's scripts")
    parser.add_argument("--ref", required=True, help="the commit measured and profiled")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--points", default="2048x1,8192x1")
    parser.add_argument("--plain", type=int, default=2, help="plain measure launches per point before its profile")
    parser.add_argument("--fallback", default="4096x2", help="the point that replaces one that does not fit")
    parser.add_argument("--prep-only", action="store_true")
    parser.add_argument("--gate", default="", help="ruff paths|cpu tests|gpu tests: the gate of --ref on one GPU")
    parser.add_argument("--screen", default="", help="base commit: a preview of --ref against it at --points")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--final", default="", help="base commit: with --gate, the full row of --ref against it")
    parser.add_argument("--gpu-cmd", default="", help="name=command: on one GPU from the root of --ref's tree")
    parser.add_argument("--cmd", default="", help="name=command: a trace query on a CPU container")
    parser.add_argument("--phases-only", action="store_true", help="only trace_phases.py over the run's traces")
    args = parser.parse_args()
    here = [f"{HERE_IN_TREE}/{name}" for name in ("modal_sft.py",)]
    needs = {args.branch: here, args.ref: list(ROW_PATHS)}
    if args.gate:
        ruff_paths, cpu_tests, gpu_tests = args.gate.split("|")
        needs[args.ref] += [*ruff_paths.split(), *cpu_tests.split(), *gpu_tests.split()]
        if args.final:
            needs[args.final] = list(ROW_PATHS)
    elif args.screen:
        needs[args.screen] = list(ROW_PATHS)
        if args.repeats < 3:
            here.append(f"{HERE_IN_TREE}/relaxed_repeats.py")
    elif args.phases_only or args.cmd:
        here += [f"{HERE_IN_TREE}/trace_busy.py", f"{HERE_IN_TREE}/trace_phases.py"]
    elif not args.gpu_cmd:
        here += [
            f"{HERE_IN_TREE}/profile_launch.py",
            f"{HERE_IN_TREE}/trace_busy.py",
            f"{HERE_IN_TREE}/trace_phases.py",
        ]
    _preflight(args.branch, needs)
    if args.gate:
        # CPU tests run on a CPU container, never on a GPU one (Suraj, 2026-12-08).
        call = modal.Function.from_name(app.name, "cpu_gate").spawn(
            args.run_id, args.branch, args.ref, ruff_paths, cpu_tests, gpu_tests, args.final
        )
        print(call.object_id)
        raise SystemExit
    if args.screen:
        call = modal.Function.from_name(app.name, "screen").spawn(
            args.run_id, args.branch, args.screen, args.ref, args.points, args.repeats
        )
        print(call.object_id)
        raise SystemExit
    if args.gpu_cmd:
        name, cmd = args.gpu_cmd.split("=", 1)
        call = modal.Function.from_name(app.name, "gpu_cmd").spawn(args.run_id, args.branch, args.ref, name, cmd)
        print(call.object_id)
        raise SystemExit
    if args.cmd:
        name, cmd = args.cmd.split("=", 1)
        print(modal.Function.from_name(app.name, "cpu_cmd").spawn(args.run_id, args.branch, name, cmd).object_id)
        raise SystemExit
    if args.phases_only:
        print(modal.Function.from_name(app.name, "phases").spawn(args.run_id, args.branch).object_id)
        raise SystemExit
    points = [point for point in args.points.split(",") if point]
    seqs = sorted({int(point.split("x")[0]) for point in [*points, args.fallback] if point})
    profile_args = None if args.prep_only else (points, args.plain, args.fallback)
    call = modal.Function.from_name(app.name, "prep").spawn(args.run_id, args.branch, args.ref, seqs, profile_args)
    print(call.object_id)
