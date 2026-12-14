# ruff: noqa: T201
"""One launch of a training row at one point with torch.profiler on every rank. It is the kit's own launch: the env,
rendered config and command come from launching.py, as `compare.py measure` builds them, and only the profiler's
overrides are added. Not a measurement: the profiled steps carry the profiler's cost. The row's data must be built
(a `measure` at the same length first). Usage, from the root of the tree measured:
  python profile_launch.py <row> <seq>x<batch> <root> <out> [wait warmup active]"""

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.getcwd())

import yaml  # noqa: E402

from scripts.benchmarks.reference.launching import (  # noqa: E402
    FITS,
    STOP_GRACE_S,
    launch_command,
    launch_env,
    launch_overrides,
    render_config,
)
from scripts.benchmarks.reference.launching import run_launch as kit_run_launch  # noqa: E402
from scripts.benchmarks.reference.rows import ROWS_FILE, load_rows, select_points  # noqa: E402

TIMEOUT_S = 1800


def main() -> None:
    row_id, key, root, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]).absolute()
    wait, warmup, active = (int(value) for value in (sys.argv[5:8] or ("6", "1", "10")))
    tree = Path.cwd()
    row = load_rows(ROWS_FILE, tree)[row_id]
    (point,) = select_points(row, key)
    env = launch_env(root, row, point, row["steps"], out)
    template = (tree / row["config"]).read_text()
    config = out / "config.yaml"
    out.mkdir(parents=True, exist_ok=True)
    config.write_text(render_config(template, env))
    profiler = [
        "--enable_torch_profiler=true",
        "--profiler_ranks=all",
        f"--profiler_wait={wait}",
        f"--profiler_warmup={warmup}",
        f"--profiler_active={active}",
        f"--profiler_output_dir={out / 'trace'}",
    ]
    command = launch_command(row, tree, config, [*launch_overrides(row, yaml.safe_load(template)), *profiler])
    variables = {**row.get("env", {}), **env, "HF_DATASETS_CACHE": str(out / "datasets-cache")}
    print(f"[profile] {' '.join(command)}", flush=True)
    started = time.monotonic()
    outcome = kit_run_launch(command, tree, variables, out / "launch.log", TIMEOUT_S, STOP_GRACE_S)
    seconds = round(time.monotonic() - started, 1)
    (out / "profile.json").write_text(json.dumps({"outcome": outcome, "seconds": seconds, "command": command}) + "\n")
    print(f"[profile] {row_id} {key}: {outcome} in {seconds} s", flush=True)
    if outcome != FITS:
        raise SystemExit(f"the profiled launch {outcome}; see {out / 'launch.log'}")


if __name__ == "__main__":
    main()
