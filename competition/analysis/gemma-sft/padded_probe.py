# ruff: noqa: T201
"""Chunked global attention and mem-efficient SDPA against fp64, on a padded batch of two at Gemma 4's global shape
(8 query heads on one KV head, head_dim 512, scale 1.0, RMS-normed inputs), with the mask transformers builds for
padded rows (causal, padded keys masked; a padded query attends the row's real keys). Errors are reported for the
real and the padded query rows apart. Run from the root of a checkout holding the chunked path, on one GPU."""

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from halo.models.attention import sdpa_flex_sliding

SEQ, GROUP, DIM, LENGTHS = 4096, 8, 512, (4096, 2500)


def rms_normed(*shape, generator):
    x = torch.randn(*shape, device="cuda", generator=generator)
    return (x * x.pow(2).mean(-1, keepdim=True).rsqrt()).bfloat16()


def err(a, b):
    return ((a.double() - b).norm() / b.norm().clamp_min(1e-30)).item()


def main() -> None:
    generator = torch.Generator(device="cuda").manual_seed(0)
    q = rms_normed(2, GROUP, SEQ, DIM, generator=generator)
    k = rms_normed(2, 1, SEQ, DIM, generator=generator)
    v = rms_normed(2, 1, SEQ, DIM, generator=generator)
    grad = torch.randn(2, SEQ, GROUP, DIM, device="cuda", generator=generator).bfloat16()
    positions = torch.arange(SEQ, device="cuda")
    lengths = torch.tensor(LENGTHS, device="cuda")
    mask = (positions[None, :] <= positions[:, None])[None] & (positions[None, None, :] < lengths[:, None, None])
    mask = mask[:, None]
    real = positions[None, :] < lengths[:, None]  # [B, S]

    q64, k64, v64 = (t.double().requires_grad_() for t in (q, k, v))
    scores = q64 @ k64.transpose(-1, -2)
    expected = (torch.softmax(scores.masked_fill(~mask, float("-inf")), -1) @ v64).transpose(1, 2)
    expected.backward(grad.double())
    del scores

    def run(name, fn):
        qq, kk, vv = (t.clone().requires_grad_() for t in (q, k, v))
        out = fn(qq, kk, vv)
        out.backward(grad)
        print(f"== {name}")
        for label, rows in (("real", real), ("padded", ~real)):
            sel = rows[:, :, None, None]
            print(f"   {label:6s} output {err(out * sel, expected * sel):.3e}")
        print(f"   dq {err(qq.grad, q64.grad):.3e}  dk {err(kk.grad, k64.grad):.3e}  dv {err(vv.grad, v64.grad):.3e}")
        print(
            f"   |dq| {qq.grad.float().norm():.4e} |dk| {kk.grad.float().norm():.4e} |dv| {vv.grad.float().norm():.4e}"
        )

    run("chunked", lambda a, b, c: sdpa_flex_sliding._chunked_causal_attention(a, b, c, mask, 1.0))

    def sdpa(a, b, c):
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
            return torch.nn.functional.scaled_dot_product_attention(
                a, b.expand(-1, GROUP, -1, -1), c.expand(-1, GROUP, -1, -1), attn_mask=mask, scale=1.0
            ).transpose(1, 2)

    run("sdpa mem-efficient", sdpa)
    print(f"== fp64 |dq| {q64.grad.norm():.4e} |dk| {k64.grad.norm():.4e} |dv| {v64.grad.norm():.4e}")


if __name__ == "__main__":
    main()
