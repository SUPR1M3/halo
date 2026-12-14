# ruff: noqa: T201
"""Gemma 4's global attention under the matmul budget (16 query heads on 2 KV heads, head_dim 512, scale 1.0,
RMS-normed q, k, v) at the row's 1024x8, 2048x4 and 4096x1 shapes: the matmul path the head runs there against the
chunked path it runs past the budget, with mem-efficient SDPA as the error yardstick. Per path: output and gradient
errors against fp64, forward+backward time, what the forward holds for backward, and the transient. Run from the root
of a checkout holding both paths, one GPU."""

import statistics

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from halo.models.attention import sdpa_flex_sliding as flex

HEADS, KV, DIM = 16, 2, 512
CASES = (
    ("1024x8, causal, no mask", 8, 1024, None),
    ("1024x8, right-padded", 8, 1024, (1024, 700, 1024, 300, 1024, 900, 512, 1024)),
    ("2048x4, causal, no mask", 4, 2048, None),
    ("2048x4, right-padded", 4, 2048, (2048, 1300, 2048, 700)),
    ("4096x1, causal, no mask", 1, 4096, None),
    ("4096x1, right-padded", 1, 4096, (2900,)),
)


def rms_normed(*shape, generator):
    x = torch.randn(*shape, device="cuda", generator=generator)
    return (x * x.pow(2).mean(-1, keepdim=True).rsqrt()).bfloat16()


def err(a, b):
    return ((a.double() - b).norm() / b.norm().clamp_min(1e-30)).item()


def case(batch: int, seq: int, lengths):
    generator = torch.Generator(device="cuda").manual_seed(0)
    q = rms_normed(batch, HEADS, seq, DIM, generator=generator)
    k = rms_normed(batch, KV, seq, DIM, generator=generator)
    v = rms_normed(batch, KV, seq, DIM, generator=generator)
    grad = torch.randn(batch, seq, HEADS, DIM, device="cuda", generator=generator).bfloat16()
    mask = None
    if lengths is not None:
        positions = torch.arange(seq, device="cuda")
        length = torch.tensor(lengths, device="cuda")
        mask = (positions[None, :] <= positions[:, None])[None] & (positions[None, None, :] < length[:, None, None])
        mask = mask[:, None]
    return q, k, v, grad, mask


def reference(q, k, v, grad, mask):
    """fp64 output and gradients, one batch row and KV group at a time to bound the score memory. A padded query that
    allows no key attends nothing (zero output and gradients), as both Halo paths give it."""
    group = HEADS // KV
    seq = q.shape[2]
    causal = torch.ones(seq, seq, dtype=torch.bool, device="cuda").tril()
    out = torch.zeros(q.shape[0], seq, HEADS, DIM, dtype=torch.float64, device="cuda")
    dq, dk, dv = (torch.zeros_like(t, dtype=torch.float64) for t in (q, k, v))
    for b in range(q.shape[0]):
        allowed = causal if mask is None else mask[b, 0]
        live = allowed.any(-1)
        for g in range(KV):
            heads = slice(g * group, (g + 1) * group)
            q64 = q[b, heads].double().requires_grad_()
            k64 = k[b, g].double().requires_grad_()
            v64 = v[b, g].double().requires_grad_()
            scores = (q64 @ k64.T).masked_fill(~allowed, float("-inf"))
            probs = torch.softmax(scores, -1).nan_to_num(0.0) * live[:, None]
            o = probs @ v64
            o.backward(grad[b, :, heads].double().transpose(0, 1))
            out[b, :, heads] = o.detach().transpose(0, 1)
            dq[b, heads], dk[b, g], dv[b, g] = q64.grad, k64.grad, v64.grad
            del scores, probs, o
    return out, dq, dk, dv


def measure(name, fn, inputs, expected):
    q, k, v, grad, mask = inputs
    qq, kk, vv = (t.clone().requires_grad_() for t in (q, k, v))

    def step():
        for t in (qq, kk, vv):
            t.grad = None
        out = fn(qq, kk, vv, mask)
        out.backward(grad)
        return out

    step()
    torch.cuda.synchronize()
    for t in (qq, kk, vv):
        t.grad = None
    torch.cuda.empty_cache()
    base_alloc, base_reserved = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
    torch.cuda.reset_peak_memory_stats()
    held_out = fn(qq, kk, vv, mask)
    held = (torch.cuda.memory_allocated() - base_alloc) / 2**30
    held_out.backward(grad)
    del held_out
    torch.cuda.synchronize()
    peak_alloc = (torch.cuda.max_memory_allocated() - base_alloc) / 2**30
    peak_reserved = (torch.cuda.max_memory_reserved() - base_reserved) / 2**30
    out = step()
    errors = tuple(err(a, b) for a, b in zip((out, qq.grad, kk.grad, vv.grad), expected, strict=True))
    del out
    times = []
    for _ in range(14):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        step()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    ms = statistics.median(times[2:])
    print(
        f"  {name:20s} out {errors[0]:.3e} dq {errors[1]:.3e} dk {errors[2]:.3e} dv {errors[3]:.3e} | {ms:7.2f} ms "
        f"(min {min(times[2:]):.2f} max {max(times[2:]):.2f}) | held for backward {held:5.2f} GiB | transient alloc "
        f"{peak_alloc:5.2f} reserved {peak_reserved:5.2f} GiB",
        flush=True,
    )
    return errors, ms


def sdpa(q, k, v, mask):
    group = HEADS // KV
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
        return torch.nn.functional.scaled_dot_product_attention(
            q,
            k.repeat_interleave(group, 1),
            v.repeat_interleave(group, 1),
            attn_mask=mask,
            is_causal=mask is None,
            scale=1.0,
        ).transpose(1, 2)


def matmul(q, k, v, mask):
    return flex._matmul_global_attention(q, k, v, mask, 1.0, mask is None)


def chunked(q, k, v, mask):
    out = flex._chunked_causal_attention(q, k, v, mask, 1.0)
    if out is None:
        raise SystemExit("the chunked path refused this call")
    return out


def main() -> None:
    print(torch.__version__, torch.cuda.get_device_name(), f"budget {flex.MATMUL_GLOBAL_BUDGET_BYTES / 2**30} GiB")
    for label, batch, seq, lengths in CASES:
        saved = batch * HEADS * seq * seq * flex._SAVED_BYTES_PER_SCORE / 2**30
        print(f"== {label} (budget measure {saved:.2f} GiB)", flush=True)
        inputs = case(batch, seq, lengths)
        expected = reference(*inputs)
        torch.cuda.empty_cache()
        results = {
            name: measure(name, fn, inputs, expected)
            for name, fn in (("sdpa mem-efficient", sdpa), ("matmul (head)", matmul), ("chunked (C1)", chunked))
        }
        (m_err, m_ms), (c_err, c_ms), (s_err, _) = (
            results["matmul (head)"],
            results["chunked (C1)"],
            results["sdpa mem-efficient"],
        )
        print(
            f"  chunked / matmul: time x {c_ms / m_ms:.3f}; error x "
            + " ".join(f"{c / m:.2f}" for c, m in zip(c_err, m_err, strict=True))
            + "; chunked / sdpa error x "
            + " ".join(f"{c / s:.2f}" for c, s in zip(c_err, s_err, strict=True))
            + " (out dq dk dv)",
            flush=True,
        )
        del inputs, expected
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
