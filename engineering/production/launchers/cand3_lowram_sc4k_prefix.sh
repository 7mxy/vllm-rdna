#!/bin/bash
# 2026-12-09 (Claude) LOW-RAM PROD CANDIDATE sc4k: low-RAM cand3 (Engram NVMe, PINPOOL 2) + 4K superchunk prefill (2048-row dense slices, compact down, FP32 sum, direct gather, k29) + IQ_HOT 49 + Codex Step 5 replay. FT27: exact (parity, 4/4 texts, long logprobs), prefill 426/540/532, c1 28.2/28.8, c2 42.6/44.5, c4 41.0, KV 519,353 (1.15x 450K).
# Exact/deterministic mode. 450K max length, KV pool ~645K tokens: 1 x ~450K or 2 x ~245K-320K concurrent.
# Measured: long decode c1 26.3 / c2 32.0 / c4 31.4 tok/s (3K-token realistic prompts); short bench c1 21.2 c2 28.8 c4 30.0;
# prefill 501 (2K) / 453 (8K) tok/s; 1x440K needle found (TTFT 19 min); 2x242K TTFT ~19.5 min, decode 8-16 tok/s at 242K.
# PREREQ (host, root, resets on reboot): echo Y > /sys/module/amdgpu/parameters/no_system_mem_limit
# /dev/shm must have ~110 GB free (shared expert pools 4 x 24.5 GiB + exchanges).
# 2026-12-09 (Claude) + FT28 LFU policy (decay 0.95, admit 2) + EXACT prefix caching (retention 2048, hits aligned to the 2048 slice) + trimcache (empty_cache after >=2048-token steps). FT40: parity PASS, 4/4 texts, long logprobs bitwise, prefix A/B 9/9 exact vs cache-off ref, tools PASS, prefill 408/514/521, c1 28.4/28.9, c2 43.3/45.2, c4 38.6, KV 519,353. Repeat TTFT 67K 156->5.7 s, 211K 520->6.4 s.
set -e
K=/opt/deepseek-v41/kernels/kp_v41
export PORT=${PORT:-18320}
export ENGRAM_IQ4=/opt/deepseek-v41/archive/dsv41-engram/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf IQ_BALANCE=1 SPLITK_CAP=4294967296
export IQ_HOT_HIST=$K/arm0/hist-iq1 GEMV_MAX_ROWS=16 NO_EAGER=1 AG_VIA_GRED=1 GEMV=1 MHC=1 GRED=1 OFFLOAD_GB=0 HOTCOLD=0
export MNBT=4096 IQ_STREAM_LOAD=1 INDEXER_DETERMINISTIC=1 IQ_ROUTE=1 IQ_GROUP_CAP=1 IQ_RELEASE_TEMPS=1 IQ_ROUTE_LIB=$K/route/build/r4/kp_route_r4.so
export IQ_FUSED_QDQ=1 TILED_PREFILL=1 DMA_AR=1 GEMV_LIB=$K/gemv/build/g5/kp_gemv_g5.so GEMV_SPLITK=1 GEMV_GATE=1 IQ_XCHG=1 IQ_BAL=1
export IQ_H5=1 IQ_HS3=1 FUSED_ACT=1 IDXTRIM=1 IDXK=$K/idxk/build/x1/kp_idx_x1.so MAXLEN=450560 PCHUNK=1 IQ_LRU=21 IQ_HOT=49 GPU_UTIL=0.96 PINPOOL_GB=28
export IQ_LIB=$K/iq2port/kern/build/k19/kp_iq_k19.so LRU_POLICY=lfu DRAFT_ALIGN_GLOBAL=1
export ENGRAM_NVME=1 PINPOOL_GB=2   # 2026-12-02 low-RAM variant: Engram rows read from NVMe on demand (exact, ENG-NVME2 11-27), frees ~110 GB
export EXTRA_ARGS='--no-enable-extensible-kv-cache --enable-auto-tool-choice --tool-call-parser deepseek_v41 --long-prefill-token-threshold 4096 --compilation-config {"cudagraph_mode":"PIECEWISE","cudagraph_capture_sizes":[1,2,4,8,12,16]} --speculative-config {"method":"dspark","num_speculative_tokens":3} --enable-prefix-caching --prefix-cache-retention-interval 2048'
export IQ_ROUTE2=1 IQ_COMBINE2=1
export EPOOL_GB=25 TOPK_REPLAY=1 SLICE_ROWS=2048 XCHG_SLICED=1 GATHER_SLICED=1 XCHG_CAP=12288 DIRECT_GATHER_MAX_ROWS=2048 XCHG_SUM_FP32=1 IQ_COMPACT_DOWN=1 HS3_UNROLL_STORE=1 IQ_SELFCHECK=0
export IQ_LIB=/opt/deepseek-v41/kernels/kp_v41/iq2port/kern/build/k29_hsout/kp_iq_k29_hsout.so DIRECT_GATHER_LIB=/opt/deepseek-v41/kernels/kp_v41/../kp_gred/build/ga2/kp_gred_ga2.so
export LFU_DECAY=0.95 LFU_ADMIT=2 PREFIX_ALIGN=2048 TRIM_CACHE=2048
# 2026-12-10 (Claude) + attention launch replay (FT46f exact; c1 30.1 vs 28.4). Replaces the Codex topk replay (pack is inside the graph).
export ATTN_REPLAY=1 ATTN_REPLAY_CHECK=3 TOPK_REPLAY=0
export ENGRAM_NVME_BATCH=1   # 2026-12-11 (Claude): batched exact Engram NVMe read (FT53: c1 +3-4%, c2 +4%, bitwise)
# 2026-12-11 (Claude) radiance-batch trims (FT60b: exact, c1 32.1/32.4 vs 30.6-30.9, c2ov 49.5 vs 45.7-47.1)
export GRED_FUSED=1 IQ_NOZERO_UP=1 MHC_LIB=/opt/deepseek-v41/kernels/kp_v41/mhc/build/m5/kp_mhc_m5.so MHC_SPLIT4=1
export INDEXER_LOGITS_MB=128   # 2026-12-11 (Claude, project owner OK 17:49Z): cap indexer prefill logits (FT68b exact, prod speed; fixes unprofiled 512 MiB OOM)
export IDX_WS_MULT=2   # 2026-12-11 (Claude): indexer prefill K-gather workspace 2x MAXLEN instead of ~16x (FT71a exact, KV pool 519K->728K)
# 2026-12-13 (Claude) combo (FT93b exact: parity PASS, 4/4, prefix/tools rc0; c1 32.4/32.6, c2 47.9, c4 42.5, pf 418/547/536 vs ctrl c1 31.1, pf32K 487):
#  HOT 51 (KV pool 727K -> 478K), h5g gy2 decode grid, vLLM decode time share 0.5 (c2/c4 stall fix), exact RS host all-reduce for >=3 MiB, Engram PAR 8.
export IQ_HOT=51 IQ_LIB=/opt/deepseek-v41/kernels/kp_v41/iq2port/kern_h5g/build/k32_h5g/kp_iq_k32_h5g.so
export DSV4_KP_IQ_H5_GY=2 DMA_AR_RS=1 DSV4_KP_DMA_RS_MIN=3145728 DSV4_KP_DMA_RS_SLOT_MIB=96 DSV4_KP_DMA_RS_CHUNKS=1 DSV4_KP_ENGRAM_NVME_PAR=8
export EXTRA_ARGS="$EXTRA_ARGS --decode-stall-budget-ms 12000 --decode-time-share 0.5"
exec bash /opt/deepseek-v41/launchers/serve_v41_iq.sh
