# ruff: noqa: T201
"""Chunked global attention at Gemma 4's global shape (16 query heads on 2 KV heads, head_dim 512, scale 1.0,
RMS-normed q, k, v), variants against fp64 and mem-efficient SDPA: output and gradient errors, forward+backward time,
and the transient memory (peak allocated and reserved above the inputs). A variant is the module's source with text
replacements, so the shipped code is the control. Run from the root of a checkout holding the chunked path, one GPU."""

import statistics
import sys
import types
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from halo.models.attention import sdpa_flex_sliding

HEADS, KV, DIM = 16, 2, 512
SOURCE = Path(sdpa_flex_sliding.__file__).read_text()

PEAK_LSE = (
    """    if logsumexp is None:
        logsumexp = torch.logsumexp(scores, dim=-1)
    probabilities = scores.sub_(logsumexp.unsqueeze(-1)).exp_()
""",
    """    if logsumexp is None:
        peak = scores.amax(dim=-1)
        probabilities = scores.sub_(peak.unsqueeze(-1)).exp_()
        if allowed is not None:
            grid.masked_fill_(~keep, 0.0)
        return probabilities, peak + probabilities.sum(dim=-1).log()
    probabilities = scores.sub_(logsumexp.unsqueeze(-1)).exp_()
""",
)
PEAK_OUT = (
    """            out[:, :, start:stop] = torch.bmm(probabilities.to(value.dtype), value[:, key_first:key_end]).view(
                rows, group, stop - start, -1
            )
""",
    """            total = probabilities.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(probabilities.dtype).tiny)
            out[:, :, start:stop] = (bmm_fp32(probabilities.to(value.dtype), value[:, key_first:key_end]) / total).view(
                rows, group, stop - start, -1
            )
""",
)
SMALL = ("CHUNKED_SCORE_BYTES = 2**28", "CHUNKED_SCORE_BYTES = 2**27")
VARIANTS = {
    "chunked (shipped, 256 MiB)": [],
    "chunked 128 MiB": [SMALL],
    "chunked, peak-relative forward": [PEAK_LSE, PEAK_OUT],
    "chunked, peak-relative forward, 128 MiB": [PEAK_LSE, PEAK_OUT, SMALL],
}


def variant(name: str, replacements) -> types.ModuleType:
    source = SOURCE
    for old, new in replacements:
        if source.count(old) != 1:
            sys.exit(f"{name}: {old!r} occurs {source.count(old)} times")
        source = source.replace(old, new)
    module = types.ModuleType(f"chunk_variant_{abs(hash(name))}")
    module.__file__ = sdpa_flex_sliding.__file__
    exec(compile(source, sdpa_flex_sliding.__file__, "exec"), module.__dict__)
    return module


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
    """fp64 output and gradients, one KV group at a time to bound the score memory."""
    group = HEADS // KV
    outs, dq, dk, dv = [], [], [], []
    seq = q.shape[2]
    causal = torch.ones(seq, seq, dtype=torch.bool, device="cuda").tril()
    allowed = causal if mask is None else mask
    for g in range(KV):
        q64 = q[:, g * group : (g + 1) * group].double().requires_grad_()
        k64 = k[:, g : g + 1].double().requires_grad_()
        v64 = v[:, g : g + 1].double().requires_grad_()
        scores = q64 @ k64.transpose(-1, -2)
        out = torch.softmax(scores.masked_fill(~allowed, float("-inf")), -1) @ v64
        out.transpose(1, 2).backward(grad[:, :, g * group : (g + 1) * group].double())
        outs.append(out.detach().transpose(1, 2))
        dq.append(q64.grad)
        dk.append(k64.grad)
        dv.append(v64.grad)
        del scores, out
    return torch.cat(outs, 2), torch.cat(dq, 1), torch.cat(dk, 1), torch.cat(dv, 1)


def measure(name, fn, inputs, expected):
    q, k, v, grad, mask = inputs
    exp_out, exp_dq, exp_dk, exp_dv = expected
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
    out = step()
    torch.cuda.synchronize()
    peak_alloc = (torch.cuda.max_memory_allocated() - base_alloc) / 2**30
    peak_reserved = (torch.cuda.max_memory_reserved() - base_reserved) / 2**30
    errors = (err(out, exp_out), err(qq.grad, exp_dq), err(kk.grad, exp_dk), err(vv.grad, exp_dv))
    del out
    times = []
    for _ in range(12):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        step()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    ms = statistics.median(times[2:])
    print(
        f"  {name:36s} out {errors[0]:.3e} dq {errors[1]:.3e} dk {errors[2]:.3e} dv {errors[3]:.3e} | "
        f"{ms:7.2f} ms | transient alloc {peak_alloc:5.2f} GiB reserved {peak_reserved:5.2f} GiB",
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


def main() -> None:
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    print(torch.__version__, torch.cuda.get_device_name())
    for label, batch, seq, lengths in (
        ("8192x1, causal, no mask", 1, 8192, None),
        ("4096x2, right-padded (4096, 2500)", 2, 4096, (4096, 2500)),
    ):
        print(f"== {label}", flush=True)
        inputs = case(batch, seq, lengths)
        expected = reference(*inputs)
        torch.cuda.empty_cache()
        base_errors, base_ms = measure("sdpa mem-efficient", sdpa, inputs, expected)
        for name, replacements in VARIANTS.items():
            module = variant(name, replacements)
            fn = lambda q, k, v, m, module=module: module._chunked_causal_attention(q, k, v, m, 1.0)  # noqa: E731
            errors, ms = measure(name, fn, inputs, expected)
            ratios = " ".join(f"{e / b:.2f}" for e, b in zip(errors, base_errors, strict=True))
            print(f"  {'':36s} vs sdpa: error x {ratios} (out dq dk dv) | time x {ms / base_ms:.3f}", flush=True)
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        shipped = variant("shipped", [])
        fn = lambda q, k, v, m, shipped=shipped: shipped._chunked_causal_attention(q, k, v, m, 1.0)  # noqa: E731
        measure("shipped, no bf16 reduced reduction", fn, inputs, expected)
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
        del inputs, expected
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
