# V4.1 IQ2_XS vLLM — toggles, carried-over levers, outside work (2026-11-22)

Best config C1: c1 14.6 / c2 21.7 / c4 25.6 / 2K prefill 199 (deterministic, recall 18/18, quality = llama.cpp within noise).

## 1. Toggles (arm0/serve_v41_iq.sh env; value in best config C1)
| Toggle | C1 | What |
|---|---|---|
| IQ (kp_iq experts from GGUF) | ON | IQ2_XXS/XS/S + IQ3_XXS expert kernels, deterministic |
| IQ_HOT=45 + IQ_HOT_HIST | ON | 45/96 hottest experts per GPU in VRAM, rest pinned RAM (UVA) |
| IQ_BALANCE | ON | per-layer expert->GPU placement balanced by router load |
| moe_gemv_hs (prefill) | ON | activation tile in LDS, bitwise = GEMV |
| IQ_PGEMM / IQ_TILE | OFF | dequant+GEMM / tiled GEMM prefill paths (both slower, rejected) |
| ENGRAM_IQ4 | ON | IQ4_NL Engram pinned 27.6 GB/GPU, GPU lookup (no host sync) |
| ENGRAM_PC | fallback | fp8 Engram via NVMe page cache + 16-thread pread (when IQ4 off) |
| IDXFIX | ON | SHUFFLE-aware decode indexer (the recall bug fix), vectorised, next_n>1 |
| NOSYNC | ON | no host syncs in SWA index merge |
| COMPMM | ON | compressor score GEMM via kp_gemv (was untuned rocBLAS) |
| GEMV (g3, ≤16 rows) | ON | deterministic skinny GEMM for small-M bf16 linears |
| MHC | ON | fused delayed-mHC kernel |
| GRED + AG_VIA_GRED | ON | RCCL-free ordered all-reduce/gather |
| DSpark 3 | ON | speculative decoding (2 = same within noise, 4 worse) |
| PIECEWISE graphs [1..16] | ON | |
| MNBT=1024 | ON | prefill chunk (2048 OOMs) |
| TOPK_FALLBACK | ON | torch.topk where Triton top-k fails to compile |
| HOTCOLD (old mxfp4) / KEEP_HOST / TunableOp | OFF | REAP-era / rejected |

## 2. From V4 prod / kernel lab
Carried over: kp_gred ordered all-reduce (prod-j30), deterministic split-K GEMM lib, RDNA2 sparse-MLA decode kernel, deterministic
top-k / canonical index flags, PIECEWISE breakable graphs, DSpark (draft weights from REAP192 ckpt), fp8 qdq MoE activation semantics.
New for V4.1 (V4 code did not cover it): IQ expert kernels, delayed-mHC kernel, SHUFFLE indexer fix (V4's RDNA2 paged-logits kernel
is 64-head only; V4.1 indexer has 32), Engram (V4 has none), compressor GEMM routing.
Not carried: kp_a2a gather (stale-slot corruption -> gred-gather), ShardQ (built on kp_a2a; V4.1 indexer differs), V4 MXFP4 MoE kernels
(experts are IQ now), J34 chunked-prefill partials (V4 attention-specific; V4.1 prefill path differs) - candidate to port.

## 3. cilla-v620 (notes/CILLA-V620-REVIEW.md)
Used: fixed-order reductions and no-atomics MoE combine (same principle as ours), V4.1 structure notes (two-stage indexer, ratio-1
layers 20-39 reuse layer 20 KV, Engram IQ4_NL rows).
NOT yet used, high value: **exact long-prompt skip (cilla PR #318)** - layers 20-39 only need the last 2,668 prompt tokens;
"roughly halves V4.1 long-prompt prefill", KL 1.5e-4, same greedy tokens. -> top prefill lever.
Rejected (lossy): DS4_GEMM16 fp16-accum GEMMs (~4x dense, lossy), YOCO=2, MMQ int8.

## 4. Outside work (web, 2026-11-22)
- vllm-project/vllm RFC #56506 DeepSeek-V4.1-Flash perf on ROCm: fused fast paths gated on hidden 7168 / inter 3072 (V4.1 is 5120/2304) -> not usable.
- vllm-gguf-plugin: Triton IQ2_XXS GEMM + fused MoE, no DeepSeek tensor map (per HF card). Triton bf16 dot doesn't compile on gfx1030; ideas only.
- opengfx1030/vllm-rdna PR #14 (BlivionIaG): V620 MoE JSON + PLE fp8 fused gather; crispyging/vllm-rdna small-message all-reduce;
  FaisalBiyari ALU attention + decode GEMMs; dany-on-demand FA-RDNA2. All Qwen-oriented; all-reduce + decode GEMM worth a look.
- ik_llama.cpp draft PR #2449 (V4.1 support, Engram from SSD, 6-7 tok/s 3090); antirez/ds4 (own GGUF/runtime); Ostinato paper (resident experts).
- No published vLLM IQ2/GGUF DeepSeek V4.1 on ROCm found — our build appears to be the only one.
