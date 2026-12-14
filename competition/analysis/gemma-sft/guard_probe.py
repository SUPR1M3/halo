# ruff: noqa: T201
"""Which guard of sdpa_flex_sliding's compiled flex_attention reads a tensor's value (a host sync per call): calls
`_block_sparse_attention` as Gemma 4's sliding layers do (head_dim 256, 16 query and 8 KV heads, window 1024, bf16,
scaling 1.0) on one GPU, with the guards logged, then a third time with `Tensor.item` reporting its Python stack. Run
from the root of a Halo checkout in the image:
  TORCH_LOGS=guards,recompiles python guard_probe.py"""

import os
import sys
import traceback

sys.path.insert(0, os.getcwd())

import torch  # noqa: E402

from halo.models.attention import sdpa_flex_sliding as flex  # noqa: E402

SEQ, HEADS, KV_HEADS, HEAD_DIM, WINDOW = 2048, 16, 8, 256, 1024


def masks(seq: int) -> list:
    positions = torch.arange(seq, device="cuda")
    allowed = (positions[None, :] <= positions[:, None]) & (positions[:, None] - positions[None, :] < WINDOW)
    return flex.row_block_masks(allowed[None, None])


def call(seq: int) -> None:
    shape = {"device": "cuda", "dtype": torch.bfloat16, "requires_grad": True}
    q = torch.randn(1, HEADS, seq, HEAD_DIM, **shape)
    k = torch.randn(1, KV_HEADS, seq, HEAD_DIM, **shape)
    v = torch.randn(1, KV_HEADS, seq, HEAD_DIM, **shape)
    out = flex._block_sparse_attention(q, k, v, masks(seq), 1.0)
    out.sum().backward()


def main() -> None:
    for seq in (SEQ, SEQ):
        call(seq)
    print("\n===== third call, Tensor.item reports its stack", flush=True)
    original = torch.Tensor.item

    def item(self):
        print(f"--- Tensor.item on shape {tuple(self.shape)} dtype {self.dtype}", flush=True)
        traceback.print_stack(limit=12)
        return original(self)

    torch.Tensor.item = item
    try:
        call(SEQ)
    finally:
        torch.Tensor.item = original
    guard_fn = flex._compiled_flex
    print("\n===== compiled flex:", guard_fn, flush=True)


if __name__ == "__main__":
    main()
