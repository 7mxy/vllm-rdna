# DeepSeek V4 Flash on gfx1030 in BF16, bitwise-reproducible (reference branch)

This branch is a reference, not a merge candidate. It carries the vLLM-tree part of the stack we have served DeepSeek V4 Flash with since 2026-11-09 (4x Radeon Pro V620, TP4 plus expert parallelism, P2P off), rebased onto current `rdna_extras` with the debug dumps removed. It's published so others on RDNA2 can reuse it. Pieces of it can become proper PRs, and two already have: #232 and #235.

## What it is

Upstream serves gfx1030 in fp16 (the launcher passes `--dtype float16`). This stack runs DeepSeek V4 Flash in **bf16**. Every reduction runs in a fixed order, so for a given prompt the server is bitwise-reproducible and matches a TP=1 checkpoint reference. Before this work, our gfx1030 V4 output was garbage. The causes were native BF16 activations narrowed to fp16, and fp16 atomic adds in the MoE epilogue.

## What is in this branch (all opt-in env switches, default off)

| Area | Files | Switches (prod value) |
|---|---|---|
| MXFP4 MoE with BF16 inputs: FP8 + UE8M0 activations, V_DOT2 with FP32 accumulation, per-slot BF16 rounding before the expert sum, deterministic K reduction (K-chunked or ordered split-K) | `csrc/rocm/mxfp4_dot2_moe.cu`, `mxfp4_dot2_common.cuh`, `rdna2_mxfp4_moe.py`, `mxfp4_utils.py` | `VLLM_RDNA2_MOE_FP8_DOT=1`, `VLLM_DSV4_MOE_DETERMINISTIC_KCHUNK=1`, `VLLM_DSV4_MOE_DETERMINISTIC_SPLITK=1`¹ |
| FP8 block-scaled dense GEMM with BF16 inputs: every split-K tile writes its own FP32 slice and the slices are summed in a fixed order (no atomics); K-major weight storage | `csrc/rocm/q_gemm_w8a16_fp8_rdna2.cu`, `rdna2_w8a16_fp8_block.py`, `BlockScaledMMLinearKernel.py` | `VLLM_DSV4_GENERIC_DENSE_BF16_FAST=1`, `VLLM_DSV4_SHARED_EXPERT_BF16_FAST=1`, `VLLM_DSV4_WO_A_BF16_FAST=1` |
| mHC: strict FP32 post (explicit rounding points, because Clang contracts nested `__fmul_rn/__fadd_rn` on gfx1030) and native fixed-order split-K pre projection for every token count | `csrc/rocm/rdna/dsv4/mhc.cu`, `rdna/ops.py`, `kernels/mhc/torch.py`, `layers/mhc.py` | `VLLM_DSV4_MHC_POST_STRICT_FP32=1`, `VLLM_DSV4_MHC_PRE_NATIVE_SPLITK=1` |
| TP reductions: wo_b partials kept in FP32 through the TP sum and rounded once; canonical (sorted) decode and prefill indexer indices | `rdna/attention.py`, `model.py`, `moe_runner.py` | `VLLM_DSV4_WO_B_FP32_REDUCE=1`, `VLLM_DSV4_WO_B_DETERMINISTIC_GATHER=1`, `VLLM_DSV4_WO_B_EAGER_REDUCE=1`, `VLLM_DSV4_WO_B_REDUCE_MODE=plain_fp32`, `VLLM_DSV4_CANONICAL_DECODE_INDICES=1`, `VLLM_DSV4_CANONICAL_PREFILL_INDICES=1` |
| FP32 SwiGLU at the BF16 projection boundaries (shared and dense MLP, MoE) | `model.py`, `rdna2_mxfp4_moe.py` | on whenever the BF16 paths are on |
| Expert-parallel route alignment over the global expert count | `rdna2_mxfp4_moe.py` | always (also in #232) |

Also used and already upstream: the tie-stable top-k (ours was `VLLM_DSV4_DETERMINISTIC_TOPK=1`), the logits gather through all-reduce (`VLLM_RDNA_LOGITS_ALLREDUCE_GATHER=1`, upstream `VLLM_RDNA_HEAD_ALLREDUCE`), and the 200K+ top-k column fix.

¹ The ordered split-K path loads a separately built library (`DSV4_SPLITK_LIBRARY`, prototype0a), which is not in this branch. Without it, use the K-chunk path, which is exact and slower.

## Not in this branch: performance hooks (out of tree in our deployment)

These run on top of the tree above as import hooks. All of them preserve the bits; each was qualified by bitwise equality with the reference.

- Exact small-M BLAS replacement and lm_head (`kp_mm`, reproduces rocBLAS's BF16-out order bit for bit; lm_head 7.6 -> 0.8 ms per call)
- One batched decode-attention launch per layer
- Fused activation quantize (QDQ)
- Tiled split-K prefill
- Row-chunked dense prefill partials
- Rank-ordered host-memory all-reduce, eager and in CUDA graphs. Now ported in-tree as #235.
- ShardQ: the prefill indexer top-k split by token across TP, gathered through host memory, because RCCL `all_gather` corrupted data on this host. About -10% prefill time at 140K.

We can publish any of these as PRs on request.

## Results (our deployment, 4x V620, DeepSeek-V4-Flash REAP K160, bf16, fp8 KV, DSpark 3 draft tokens)

- **Exactness:** the token IDs of a 59K-token generation, and the teacher-forced logprob bits, are equal to the reference capture, in every promotion since J19. Output is byte-identical across short, medium and long prompts between stages.
- **Speed (J34/J35):** c=1 about 30 tok/s decode, c=4 about 70 tok/s aggregate, prefill about 500 tok/s at 32K, context up to 200K (validated at 202K).

## Serving configuration

`--dtype bfloat16 --tensor-parallel-size 4 --enable-expert-parallel --kv-cache-dtype fp8 --compilation-config '{"cudagraph_mode": "PIECEWISE", "cudagraph_capture_sizes": [1,2,4,8,12,16]}' --speculative-config '{"method": "dspark", "num_speculative_tokens": 3}'`, with `VLLM_USE_BREAKABLE_CUDAGRAPH=1`, `VLLM_USE_V2_MODEL_RUNNER=1`, `VLLM_ROCM_USE_AITER=0`, `VLLM_RDNA_FORCE_FP16=0`, `NCCL_P2P_DISABLE=1`, `HSA_FORCE_FINE_GRAIN_PCIE=1`, plus the switches in the table above.

## Status

The tree part applies to `rdna_extras` (6 small conflicts, resolved here). It has not been rebuilt or re-qualified on this exact branch: the numbers above come from our 0.31-based production tree with the same kernels.
