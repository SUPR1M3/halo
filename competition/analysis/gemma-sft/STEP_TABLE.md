# Section 4: every step of the map against every question

Row gemma4-26b-a4b-sft-ep2, base db5cca3f, 2x B200, from sft-profile-1 (NIGHT_LOG section 3). Times are ms per
step on rank 0 under the profiler, at 2048x1 / 8192x1. "S" marks a step whose code is in a sensitive path
(`.github/sensitive-paths`): a change there needs Suraj's informed approval, so its ideas go to IDEAS_DEFERRED.md.

Questions:
- Q1: is the step necessary?
- Q2: is the result the same each step?
- Q3: is all of its output used?
- Q4: can it overlap another step?
- Q5: is the GPU idle while the CPU works?
- Q6: are there many small kernels?
- Q7: is data converted or copied?
- Q8: is there a general path where a special path is possible?
- Q9: is the work balanced between ranks?
- Q10: is it bound by memory, compute, communication or launches?
- Q11: does a library have a faster option?
- Q12: can the change make a point fit?

## 1. Data fetch, collate, H2D (trainer loop, `_run_epoch`; S)

GPU time 0 / 0; host gaps at the step start (`_run_epoch` 65.8 at 2k).

- Q1: yes.
- Q2: no; the batches differ.
- Q3: yes.
- Q4: already 2 dataloader workers; the H2D copy is small (1 row of ids).
- Q5: yes, at the step start. The gap is mostly the previous step's host tail: the loss `.item()` in `step_guard`
  drains the GPU, then the next forward starts from an empty queue.
- Q6: no.
- Q7: no.
- Q8: no.
- Q9: the kit's sequential sampler gives each rank different rows, so the token counts differ per rank. It is the
  row's data, not ours to change.
- Q10: host latency.
- Q11: no.
- Q12: no.

## 2. Token and efficiency metrics (`token_metrics`, `_accumulate_attention_flops`, `world_metrics`; S)

GPU time under 1 ms; host gaps 15.7 + 1.1 at 2k, 15.9 + 65.4 at 8k (the frame at the step start).

- Q1: the row sets `enable_efficiency_metrics: true` (config, not ours). The work is needed, but not on the
  critical path.
- Q2: `_extract_document_lengths` and `flops_for_documents` are recomputed per micro-batch. The input differs each
  step, so they cannot be computed once.
- Q3: read once per optimizer step (`drain_step_work`).
- Q4: it could run after the forward is queued; it already makes no host sync.
- Q5: about 10-15 small launches per step, before the forward.
- Q6: yes, about 10-15 tiny elementwise kernels.
- Q7: `.long()` casts on small tensors.
- Q8: no.
- Q9: n/a.
- Q10: launches.
- Q11: no.
- Q12: no.

## 3. FSDP2 pre-forward all-gather (`fsdp.py first_pre_forward`, NCCL all-gather; S)

GPU time: all-gather 7.5 / 7.1; gaps 19.5 / 21.0.

- Q1: yes, ZeRO-2/3 parameters.
- Q2: yes, the same parameters every step.
- Q3: yes.
- Q4: FSDP2 prefetches the next layer's gather. The first layer's gather is exposed.
- Q5: 90 `cudaStreamWaitEvent` per step, which are not syncs. The host time is Python over about 600 parameters.
- Q6: no.
- Q7: no.
- Q8: no.
- Q9: balanced.
- Q10: host (the Python per parameter).
- Q11: FSDP2 `set_modules_to_forward_prefetch` exists. Halo already orders the prefetch.
- Q12: no.

## 4. Sliding attention, 25 layers (`sdpa_flex_sliding._block_sparse_attention`, compiled FlexAttention)

GPU time: flex forward + backward 11.9 / 46.6; `_padded_rows` gap 11.0, `_block_sparse_attention` gap 10.5 / 9.9.

- Q1: yes.
- Q2: the block masks are built once per mask and shared by the 25 layers (already cached).
- Q3: yes.
- Q4: no.
- Q5: **25 host syncs per step**, one per call, from a Dynamo guard of the compiled `flex_attention` that reads a
  tensor value. Every one drains the queue.
- Q6: per call: pad, contiguous, cat, transpose and contiguous copies around the kernel.
- Q7: `_padded_rows` pads or copies q, k and v, and the output `transpose().contiguous()` is a copy. At
  2048 = 16 tiles there is no padding, only `.contiguous()` on a row split.
- Q8: the kernel options are already tuned for head_dim 256 on SM100.
- Q9: balanced.
- Q10: launch/host-bound at 2k, compute at 8k.
- Q11: FlexAttention's own `BlockMask` caching and `torch.compiler` `mark_static` options. The guard needs the GPU
  probe to know which one.
- Q12: no.

## 5. Global attention, 5 layers (head_dim 512, 2 KV heads)

Matmul path at 2k; SDPA mem-efficient at 8k: 338.1 ms, of which backward is 305.5.

- Q1: yes.
- Q2: no.
- Q3: yes.
- Q4: no.
- Q5: none at 8k with no mask. The matmul path makes none either.
- Q6: no.
- Q7: **SDPA repeats each KV head 8x (`repeat_kv`) for the mem-efficient kernel**, and its sm80 cutlass kernel runs
  on SM100.
- Q8: **yes. Past the budget a causal call falls to SDPA's general kernel, where chunked 16-bit GEMMs with fp32
  logits (the matmul path's numerics, recomputed per chunk) fit Gemma 4's head_dim 512.** Idea C1.
- Q9: balanced.
- Q10: **compute, at about 45 TFLOP/s on the mem-efficient backward.**
- Q11: FA4 and cuDNN do not take head_dim 512 at these versions (`FLASH_MAX_HEAD_DIM` 256), and FlexAttention has
  the same limit in Halo.
- Q12: **yes, possibly.** The chunked path saves no repeated K/V (about 0.27 GiB per layer at 8k) and no scores.
  16k and 32k did not fit on B200 at base; worth a probe after C1.

## 6. RMS norms (Liger `native_rms_norm_forward`; gap 15.6 at 2k)

GPU time 7.8 / 27.3.

- Q1: yes.
- Q2: no.
- Q3: yes.
- Q4: no.
- Q5: the gap is host Python in the Liger wrapper (`fused_modules.py`).
- Q6: about 8 norms per layer (q/k/v norms, pre/post attention, pre/post MLP), each its own launch.
- Q7: no.
- Q8: fusing the norm with the residual add (Gemma 4 has post-norms) is possible, but `halo/model_loading/liger`
  is not sensitive.
- Q9: balanced.
- Q10: launches at 2k, memory at 8k.
- Q11: Liger has `LigerRMSNorm` with an in-place option; Halo uses its own fused module.
- Q12: no.

## 7. MoE router, permute, sort (`families/gemma4.py`, `moe_permute`, `moe_route_sort`; S)

GPU time 7.9 / 25.3.

- Q1: yes.
- Q2: no.
- Q3: yes.
- Q4: no.
- Q5: `_resolve_capacity` gap 0.31 at 8k.
- Q6: several small kernels per layer.
- Q7: no.
- Q8: already fused (Halo's atomic-free permute).
- Q9: the token counts per expert differ; dropless.
- Q10: memory.
- Q11: no.
- Q12: no.

## 8. DeepEP dispatch and combine (S)

GPU time 13.2 / 25.4. Ranges: dispatch 18.4 / 51.7, combine 7.5 / 10.5.

- Q1: yes.
- Q2: no.
- Q3: yes.
- Q4: overlapping dispatch with the shared MLP (Gemma 4 has a dense MLP beside the experts) is possible, but S.
- Q5: `dispatch_forward` gap 9.5 / 9.0 (host work between the two halves).
- Q6: no.
- Q7: no.
- Q8: no.
- Q9: as routing gives.
- Q10: communication (NVLink).
- Q11: DeepEP V2 is already in the image.
- Q12: no.

## 9. Expert grouped GEMM + GLU (`halo/kernels/grouped_mm.py`, `fused_glu.py`; S for fused_glu)

GPU time 23.8 + 2.2 / 56.8 + 7.4.

- Q1: yes.
- Q2: no.
- Q3: yes.
- Q4: no.
- Q5: `_glu_forward` and `_as_rows` gaps of about 1.7 at 8k.
- Q6: no.
- Q7: no.
- Q8: the cutlass grouped GEMM on SM100 is already the special path.
- Q9: n/a.
- Q10: compute.
- Q11: fp8 and DeepGEMM did not help (agent-docs/optimization/README.md). No new reason.
- Q12: no.

## 10. Dense GEMMs (attention projections, dense MLP, LM head)

GPU time 23.3 / 75.3.

- Q1: yes.
- Q2: no.
- Q3: the LM head over all positions, where only labelled positions count. Liger's fused cross-entropy already
  avoids materializing the logits. Gemma 4 softcaps the logits (30.0), so the loss is Liger's.
- Q4: no.
- Q5: no.
- Q6: no.
- Q7: no.
- Q8: no.
- Q9: n/a.
- Q10: compute.
- Q11: no.
- Q12: no.

## 11. Loss (Liger cross-entropy) and logits

GPU time 8.1 / 20.5; 3 host syncs.

- Q1: the syncs are not needed for the result. They are Liger's own `.item()` (the token count and an `equal`
  check), and `halo/model_loading/liger/cross_entropy.py` wraps it.
- Q2: no.
- Q3: logits only at labelled positions: with `train_on_completions_only` only the assistant turns are labelled (the share is not
  measured yet).
  Idea L2.
- Q4: no.
- Q5: **3 syncs** (`cross_entropy_forward` `.item()` x2, the backward's `torch.equal`).
- Q6: no.
- Q7: no.
- Q8: no.
- Q9: n/a.
- Q10: memory and compute.
- Q11: Liger's fused linear cross-entropy. Check whether Halo takes it on Gemma 4 (softcap).
- Q12: possibly (logits memory at 32k).

## 12. Backward (autograd thread)

GPU time 110.0 / 560.5. The phases are the sum of the steps above in reverse. The gradient-checkpointing input
alias (`_call_with_gradient_carrying_input`, 30.0 gap at 2k) runs although `gradient_checkpointing: false`.

- Q1: it is the layer's `__call__` wrapper (S, `gradient_checkpointing.py`) that runs on every layer. Check its cost
  when no checkpointing is on.
- Q2 to Q12: see the forward steps.

## 13. FSDP reduce-scatter, gradient presence agreement (`fsdp.py`; S)

GPU time: reduce-scatter 7.2 / 6.9, all-reduce 3.8 / 5.9.

- Q1: `_agree_unsharded_grad_presence` exists for image rows, so a text-only Gemma 4 run could skip it. S.
- Q2: **yes. On a text-only row the presence pattern is the same every step.** It could be agreed once and cached,
  but S.
- Q3: yes.
- Q4: reduce-scatter already overlaps the backward.
- Q5: **4 `cudaStreamSynchronize` per step** (`torch.tensor` + `tolist`).
- Q6: no.
- Q7: no.
- Q8: yes (text-only).
- Q9: balanced.
- Q10: host syncs.
- Q11: no.
- Q12: no.

## 14. Gradient norm and clip (`grad_clipping._compute_global_grad_norm`; S)

GPU time 12.9 / 12.9 (`multi_tensor_apply`).

- Q1: `max_grad_norm: 1.0` is the row's config. Needed.
- Q2: no.
- Q3: yes.
- Q4: no.
- Q5: 4 wait events, no sync.
- Q6: `_foreach_norm` over about 600 tensors.
- Q7: no.
- Q8: the norm could fold into the AdamWBF16 kernel's first read of the gradient. The optimizer reads every gradient
  anyway, but the clip coefficient is needed before the update, so it would need two passes. No gain.
- Q9: n/a.
- Q10: memory. About 26 GB of bf16 gradients read in about 13 ms is about 2 TB/s, a quarter of HBM bandwidth (8 TB/s):
  `_foreach_norm` over about 600 tensors does not reach the bound. Idea N1.
- Q11: no.
- Q12: no.

## 15. AdamWBF16 (`halo/optimizers/adamw_bf16.py`)

GPU time 27.9 / 27.9 in 3 launches; host tables rebuilt every step (`_launch_tables`).

- Q1: yes.
- Q2: **the launch tables (pointers, sizes) are the same every step**; only the step count and lr change. Rebuilt
  on the host each step. Idea O1.
- Q3: yes.
- Q4: no.
- Q5: the host table work and pinned copies (`_fused_update` about 627 parameters per step, `_splitmix64` 1.25k
  calls).
- Q6: no (3 launches).
- Q7: no.
- Q8: no.
- Q9: n/a.
- Q10: memory: about 13 B parameters per rank, read and written in about 28 ms, near the HBM bound.
- Q11: no.
- Q12: no.

## 16. Logging, step guard, the kit's recording

2 syncs (`step_guard`) and 4 `nonzero` (the kit's `batch_digest`, not changeable).

- Q1: the loss `.item()` with `logging_steps: 1` is the row's config. The step guard reads the verdict one step late
  by design (S).
- Q2: no.
- Q3: yes.
- Q4: no.
- Q5: yes. The kit's own syncs stay.
- Q6: no.
- Q7: no.
- Q8: no.
- Q9: n/a.
- Q10: host syncs.
- Q11: no.
- Q12: no.

## Known facts from the plan, checked

- Expert compute against combine: at 2k the `ep.expert_compute` range is 60.5 ms against combine 7.5 and dispatch
  18.4 (70% / 9% / 21% of the MoE ranges). At 8k it is 70.9 / 10.5 / 51.7. Dispatch is larger here than in the docs'
  numbers for other models.
- Grouped GEMM, the permute, Liger and FlexAttention on the sliding layers are all on. Nothing to "add".
- The levers that did not help are not retried: no fp8/fp4, DeepGEMM, torch.compile on the MoE, or sub-bf16 master
  weights.
