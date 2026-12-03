# ruff: noqa: T201
"""Whether a Halo checkout's coordinated map gets the same `datasets` fingerprint in two launches: two fresh processes,
PYTHONHASHSEED 1 and 2, each tokenizing three texts with Gemma 4's tokenizer through `coordinated_map` at 2 workers
from the checkout in the current directory. Run inside the Halo image, from the checkout's root:
  python <this file>            # prints both fingerprints and "stable" or "unstable"; exit code 0 either way"""

import json
import os
import subprocess
import sys
import tempfile

GEMMA = "google/gemma-4-26B-A4B-it"
LAUNCH = """
import json, sys
from datasets import Dataset
from transformers import AutoTokenizer
from halo.data.pipeline.coordinated_map import coordinated_map
from halo.data.pipeline.text_rows import build_text_row_processor

tokenizer = AutoTokenizer.from_pretrained(sys.argv[1])
rows = Dataset.from_dict({"text": ["Hello world.", "def f(x):\\n    return x", "  spaced  out "]})
mapped = coordinated_map(
    rows, build_text_row_processor(tokenizer, 4096, truncate=False), desc="launch", num_proc=2, remove_columns=["text"]
)
print(json.dumps({"fingerprint": mapped._fingerprint, "ids": [list(ids) for ids in mapped["input_ids"]]}))
"""


def main() -> int:
    launches = []
    for seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": seed, "HF_DATASETS_CACHE": tempfile.mkdtemp()}
        result = subprocess.run(
            [sys.executable, "-c", LAUNCH, GEMMA], cwd=os.getcwd(), env=env, capture_output=True, text=True
        )
        if result.returncode:
            print(result.stderr[-3000:])
            return 1
        launches.append(json.loads(result.stdout.strip().splitlines()[-1]))
    first, second = launches
    print(json.dumps({"seed_1": first["fingerprint"], "seed_2": second["fingerprint"]}))
    print("ids equal:", first["ids"] == second["ids"])
    print("stable" if first["fingerprint"] == second["fingerprint"] else "unstable")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
