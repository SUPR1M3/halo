"""pytest plugin for the Mac: Halo's modules without torch (serial_profile.HaloFinder), release tokenizers from the
local copies of the rows' tokenizer files."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
_argv = sys.argv
sys.argv = ["x", "none"]
import serial_profile as sp  # noqa: E402

sys.argv = _argv
sys.meta_path.insert(0, sp.HaloFinder)
from transformers import AutoTokenizer  # noqa: E402

import tests.common.tokenizers as tk  # noqa: E402

D = Path(os.environ["E_TOKDATA"])
LOCAL = {
    "google/gemma-4-26B-A4B-it": D / "gemma-tok",
    "Qwen/Qwen3-0.6B": D / "qwen-tok",
    "unsloth/gpt-oss-20b-BF16": D / "gptoss-tok",
}
tk.load_cached_tokenizer = lambda name, **kw: AutoTokenizer.from_pretrained(LOCAL[name], **kw)
if os.environ.get("E_STUB_TOKENIZATION"):  # the multi-process tokenize_dataset tests run on Modal only
    sp.HaloFinder.STUBS["halo.data.preprocessed.tokenization"] = {"tokenize_dataset": None}
    sp.HaloFinder.STUBS["halo.data.preprocessed.metadata"] = {"PreprocessingConfig": None}
