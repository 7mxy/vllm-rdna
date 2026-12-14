# V4.1-Flash-1017 GSQ-RCO "IQ2_XS" (full 384 experts) in our gfx1030 vLLM — port plan (2026-11-20)

Why: quality screen 2026-11-20 — IQ2XS (llama.cpp) GPQA 8/10, MGSM 11/11, HumanEval 10/10; project owner: "IQ2_XS is good quality, make a start in vLLM".
Owner: Claude (kernel work). Executing agents may run P0/P2 tests and windows only.

## P0 inventory (DONE) — `inventory.py`, `inventory-iq2xs.json`
Source: /opt/deepseek-v41/cold-storage/models/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS (shards 1-5, 155.2 GB, arch `deepseek41`, 40 blocks, 384 experts, 6 active).
"IQ2_XS" is a per-tensor MIX (GSQ-RCO allocation). Routed experts are stacked 3-D `blk.N.ffn_{gate,up,down}_exps`:
| type | gate | up | down | GB |
|---|---|---|---|---|
| IQ2_XXS | 29 | 29 | 18 | 88.8 |
| IQ2_XS | 8 | 8 | 11 | 35.4 |
| IQ2_S | 3 | 3 | 10 | 23.2 |
| IQ3_XXS | – | – | 1 | 1.7 |
Dense: Q5_K (attn q_b/output_a/output_b, shared experts, embed/output, engram_kv), Q8_0 (attn_q_a, attn_kv), BF16 (router ffn_gate_inp,
indexer proj, compressor, some attn_q_b), F32 (norms, mHC hc_*, sinks, biases). No MTP/DSpark tensors in the GGUF. Engram tables are the separate
`DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` (110 GB).

## Design: convert offline, do NOT add a GGUF loader to vLLM
P1 `convert_iq2.py`: GGUF -> vLLM-loadable safetensors dir on local disk with our deepseek_v41 parameter names.
- Dense tensors: dequantize (gguf CPU dequant) to bf16 (or fp8 block like the original where our kernels expect fp8). ~5.7 GB Q5_K -> ~16 GB bf16
  total, TP-sharded = small. Reuses every existing dense kernel (kp_gemv, mHC, attention, split-K) unchanged.
- Routed experts: keep RAW ggml blocks as uint8 tensors per (layer, proj) + a per-tensor type code; new MoE quant method `kp_iq` in vLLM.
- Engram: reuse our existing fp8 safetensors shards 47/48 on NVMe (page-cache backend), not the IQ4_NL GGUF (verify equivalence on a sample).
- DSpark: not in the GGUF; optionally load the DSpark draft from the REAP192 checkpoint later (own 128 experts, unpruned).
P2 CPU reference dequant for IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS (port of ggml grids iq2xxs_grid, iq2xs_grid, iq2s_grid, iq3xxs_grid, ksigns),
  bit-exact vs `gguf.quants.dequantize` on real tensors. Tests on CPU.
P3 [CLAUDE ONLY] HIP kernels, deterministic (fixed reduction order, no atomics):
  - decode: MoE GEMV with on-the-fly IQ dequant (wave per output column like kp_gemv; 256-weight super-blocks), all 4 types;
  - prefill: dequant-to-bf16 tile into workspace + existing deterministic split-K GEMM;
  - microbench + exactness vs CPU reference (gemv_window.sh pattern), single GPU.
P4 integrate into rdna2 MoE path with hot/cold (raw block bytes offloaded to pinpool, hot in VRAM). ~145 GB experts -> ~36 GB/rank.
  NEEDS the full 251 GiB RAM (DIMM P0F0) for the pinned cold tier.
P5 validation: determinism gate + agreement vs llama.cpp on the same GGUF (greedy token agreement over N prompts, logprob gap), then the
  quality screen (run_quality.sh) — must match the llama.cpp screen within noise; then c1/c4/prefill.

## Estimate
P1+P2 ~1-2 days (CPU only), P3 3-5 days, P4 1-2 days, P5 1 day + windows. Total 1-2 weeks.

## Notes 2026-11-20 18:40Z
- Reference dequant: gguf-py 0.19.0 (iq2port/venv) implements IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/Q5_K/Q8_0 in numpy -> golden reference for kernels.
- vLLM side: model = vllm.models.deepseek_v41 (registry.py:378). Checkpoint names (REAP192): layers.N.attn.{wq_a,wq_b,wkv,wo_a,wo_b}.{weight,scale}
  (fp8 block, ue8m0), layers.N.ffn.experts.E.{w1,w2,w3}.{weight,scale} (fp4), layers.N.ffn.shared_experts.*, ffn.gate.{weight,bias,bias_vl},
  hc_{attn,ffn}_{base,fn,scale}, embed, head, norm, mtp.* (DSpark), vision.*/aligner.* (skipped: --language-model-only).
- Fp8Config supports ignored_layers -> converted dense layers can be bf16 (no lossy Q5_K->fp8 requant).
- MoE path today: experts/rdna2_mxfp4_moe.py (RDNA2Mxfp4MoEExperts): dynamic fp8 activation qdq + deterministic mxfp4 x fp8 GEMM.
  New `kp_iq` experts class mirrors it: raw IQ blocks, bf16/fp32 activations (no q8_1 activation quant -> more accurate than llama.cpp).
- GGUF name map (to verify per tensor): attn_q_a->wq_a, attn_q_b->wq_b, attn_kv->wkv, attn_output_a->wo_a, attn_output_b->wo_b, attn_sinks->attn_sink,
  attn_q_a_norm->q_norm, attn_kv_a_norm->kv_norm, ffn_gate_inp->ffn.gate.weight, exp_probs_b->gate.bias, exp_probs_b_vl->gate.bias_vl,
  ffn_{gate,up,down}_exps->experts w1/w3/w2, *_shexp->shared_experts, hc_* direct, indexer.*/attn_compressor_* -> indexer/compressor (check).

## 2026-11-20 19:09Z kp_iq k2 GPU test PASS (kern/out/*/result.json)
All 4 types: dequant BITWISE equal to gguf-py; moe_gemv vs fp64 rel err 1.6-2.4e-7; deterministic; moe_gemv_e (graph-safe) bitwise = moe_gemv.
Bench (1 GPU, full 384-expert tensor in VRAM): 6 routes x 1 token 0.11 ms (162-224 GB/s); 24 routes x 4 tokens 0.41-0.46 ms (179-236 GB/s);
expert-major variant 0.23-0.40 ms (empty-block overhead on a 384-wide grid; 96 local experts in EP4).
Next: first boot with arm0/serve_v41_iq.sh via window_tune.sh SERVE=serve_v41_iq.sh (eager), self-check + determinism + quick bench.

## 2026-11-21 status (IQ2_XS hybrid in vLLM)
- Quality parity with llama.cpp after kp_v41_idxfix (decode indexer SHUFFLE layout): screen 8/10, 11/11, 10/10; recall 18/18.
- Bench (bench-results.jsonl): I3 eager 6.9/14.1/76 -> B1 graphs 7.8/14.2/75 -> B2 compact GEMV + vector indexer 8.0/14.3/49 ->
  B3 per-expert hot/cold (router hist arm0/hist-iq1, IQ_HOT=53 of 96 local, ~87-97% route hit) + prefill no-sync: 9.75 / 22.1 / 93.
- Recipe B3: arm0 SERVE=serve_v41_iq.sh NO_EAGER=1 EXTRA_ARGS=<PIECEWISE [1,2,4]> AG_VIA_GRED=1 GEMV=1 MHC=1 GRED=1 OFFLOAD_GB=0 HOTCOLD=0
  MAXLEN=16384 IQ_HOT_HIST=arm0/hist-iq1 IQ_HOT=53 PINPOOL_GB=24 ./window_tune.sh   (kp_iq k4, idxfix vec, nosync default on)
- Next: re-profile B3; EP imbalance (gred waits); raise hot set if KV allows; prefill IQ GEMM tile; fast 32-head decode indexer; DSpark.
- 13:40Z D1 DSpark 3: c1 12.07 / c4 19.7 / prefill 88, acceptance 2.5-3.3, recall OK, deterministic. Recipe: B7 + IQ_HOT=45 PINPOOL_GB=26
  GEMV_LIB=gemv/build/g3/kp_gemv_g3.so GEMV_MAX_ROWS=16 capture [1,2,4,8,12,16] --speculative-config {"method":"dspark","num_speculative_tokens":3}.
  Rejected today: prefill dequant+GEMM (B4), tiled prefill GEMM k7 (B8, skewed routing re-reads weights). 
- 14:30Z D2 = D1 + Engram dedupe + 16-thread pread: c1 12.85 / c4 21.6 / prefill 117.6 (best). Engram stage still blocks on the ids D2H
  (~130 ms avg, = waiting for the in-flight step): inherent with a CPU page-cache Engram under async scheduling (next step's token ids are
  GPU-only). Structural fix idea [CLAUDE ONLY]: use the GGUF Engram IQ4_NL table (110 GB, vs 203 GB fp8) PINNED in host RAM and read it
  zero-copy from a GPU lookup kernel (IQ4_NL dequant) -> no CPU in the loop, graph-capturable. Needs the full 251 GiB RAM
  (110 GB Engram + ~65 GB cold experts pinned < 190 GiB TTM cap). Quality check needed (IQ4_NL vs fp8 Engram; llama.cpp already uses it).
- 15:22Z PR4 c4 profile with DSpark died: RPC sample_tokens timeout under profiler (possible hang; not seen in 14 unprofiled windows).
- 17:27Z D4 BEST (all local: model /opt/deepseek-v41/model-storage/models/V41-IQ2XS-hybrid-local on SATA, Engram NVMe): c1 13.28 / c4 22.26 / prefill 119.7,
  boot ~14 min. Gotcha: right after big file copies the run was 40% slower (D3) - host memory state / THP; check AnonHugePages > 0 during a run.
- 20:02Z P3 prefill 183.7 (+50%): MNBT=1024 SPLITK_CAP=4GiB + kp_iq k8 moe_gemv_hs (x tile in LDS, bitwise = GEMV). c1 13.0 / c2 18.7 / c4 22.8.
  MNBT 2048 OOMs (HSA_STATUS_ERROR_OUT_OF_RESOURCES) even at IQ_HOT 40.
- 21:08Z PAUSED for DIMM work (project owner). P4 (IQ_BALANCE=1 per-layer load-balanced expert placement, else = P3) was stopped mid-boot ->
  RERUN FIRST after reboot: cd arm0 && ARM=P4-balanced IQ_BALANCE=1 MNBT=1024 SPLITK_CAP=4294967296 IQ_HOT_HIST=$PWD/hist-iq1 IQ_HOT=45
  PINPOOL_GB=26 GEMV_LIB=../gemv/build/g3/kp_gemv_g3.so GEMV_MAX_ROWS=16 SERVE=serve_v41_iq.sh NO_EAGER=1 EXTRA_ARGS=<PIECEWISE [1,2,4,8,12,16]
  + dspark 3> AG_VIA_GRED=1 GEMV=1 MHC=1 GRED=1 OFFLOAD_GB=0 HOTCOLD=0 MAXLEN=16384 PROBE=1 PROBE_SIZES=200 ./window_tune.sh
  After reboot check: free -g ~251, TTM pages_limit 49807360, journalctl -k -b 0 | grep -A8 'Hardware Error' empty.
  Then (if RAM 251): IQ4_NL Engram pinned + GPU lookup (SATA has 166 GB free for it).

## 0.34 rebase (project owner approved 2026-11-22 08:35Z, after 8K prefill measurement)
- Clone: /opt/deepseek-v41/vllm-rdna @ 9031c79a0 (main, blobless). NVMe has ~75G free.
- Hook symbol audit vs 0.34: all present (ParallelEngramEmbedding moved to deepseek_v41/common/engram.py; nvidia.engram gone).
  _forward_csa2_full, _run_parallel_input_projections, combine_topk_swa_indices, rocm_fp8_(paged_)mqa_logits, top_k prefill: present.
- Bounded replay upstream: cache_config.swa_bounded_replay, window=config.sliding_window (128). Note: if layers 21-39 read ONLY layer-20 KV,
  later-layer rows feed only themselves -> 128 may be exact (window needed for DSpark hidden states, cf. drafter check model.py:1010).
  cilla's 2668 may be conservative. VERIFY by greedy+logprob compare replay on/off before trusting either.
- Research-thread plan (artifact 66utHqXyczbFeyCVzjrYJ4): base rdna_extras (== main 9031c79a0 as of 08:40Z), 3-5 days (~1 GPU).
  Drop draft_lm_head/cand_logits (gfx942 monokernel); keep fused_markov (lift CDNA gate). High-risk: model runner/graphs (V1 runner removed #63373),
  amd/model.py, amd/rocm.py, sparse_attn_indexer. Med-high: GGUF loader seam + >256-expert guard 8c42908a2, Engram (+909/-190).
  Free: #59468, DSpark #57770/#64476/#62784/#61451, mlock pinned host mem, top-k fixes. Collective lead: open PR #67433; pick #64145.
  Gates: G1 replay OFF greedy tokens+logprobs == 0.31 and perf within 3% of 14.6/25.6/199; G2 replay ON exact vs OFF.
