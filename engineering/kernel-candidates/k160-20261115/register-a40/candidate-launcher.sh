#!/usr/bin/env bash
# J36 register addon: qualified A2, unchanged J35 model/runtime/context/KV/DSpark settings.
# J35 (2026-11-14) = J34 + ShardQ: prefill indexer top-k token-sharded across TP ranks, rows shared through kp_a2a
# (host-shm; RCCL all_gather corrupts on gfx1030). Runtime = frozen /opt/deepseek-v41/model-storage/dsv4-j35-runtime (J34 tree + the
# gated indexer branch), modules prod-j35/. Exact-diff short/mid/long byte-identical to J34. Rollback: j35 -> j34 conf
# (prod-j35/j16.conf.j34-backup).
# J34 (2026-11-12) = J33 + row-chunked prefill dense split-K partials (DSV4_KP_DENSE_CHUNK_ROWS=128, prod-j34/): exact, cuts the
# 384 MiB prefill partials peak ~4x (more VRAM headroom). Arm j16kxz: 59K ids + TF bitwise vs j16ai1; speed unchanged. Rollback: j34 -> j33.
# J33 (2026-11-12) = J32 + pipelined reduce-scatter exchange (DSV4_KP_SHM_RS=2) + exact dense kernel for 9..16-row steps
# (DSV4_KP_DENSE_ROWS=1), prod-j33/. Arm j16kxr: 59K ids + TF bitwise vs j16ai1; 59K TTFT 125.6/123.5 s; c3 real 58.6; bench c4 101.8.
# Rollback: j33 -> j32 in j16.conf.
# J32 (2026-11-12) = J31 + reduce-scatter/all-gather host exchange for prefill reduces (prod-j32/kp_shm_reduce.py, DSV4_KP_SHM_RS=1).
# Arm j16kxp: 59K ids + TF bitwise vs j16ai1; 59K TTFT 129.8/130.1 -> 125.8/126.1 s (~3%); decode unchanged. Rollback: j32 -> j31.
# J31 (2026-11-12) = J30 + GPU-only ordered reduce for the in-graph decode reduces too (prod-j31/kp_gred_graph.py, DSV4_KP_GRED_GRAPH=1).
# Arm j16kxd: 59K ids + TF bitwise vs j16ai1; c1 real 28.5 -> 30.1, c3 53.4 -> 57.1, bench c4 98.7. Rollback: j31 -> j30 in j16.conf.
# J30 (2026-11-12) = J29 + GPU-only ordered reduce for eager decode-sized reduces (prod-j30/kp_shm_reduce.py + kp_gred_g2.so,
# DSV4_KP_SHM_GPU=1 SHM_ROWS=0 GRED_MAX_ROWS=64; prefill keeps the host shm exchange). Arms j16kxb (59K ids + TF bitwise; c1 28.5,
# c3 53.4) and j16kxc (44,416 reduces self-checked bitwise, 0 mismatches). Rollback: j30 -> j29 in j16.conf.
# J29 (2026-11-12) = J28 + one batched decode-attention launch per layer (prod-j29/, DSV4_KP_ATTN_BATCHED=1).
# Arm j16kx8: 59K ids + TF bitwise vs j16ai1; c4 outputs identical to J28; c1 real 25.1 -> 27.0, c3 45.6 -> 51.0, bench c4 78.9 -> 89.3.
# Rollback: j29 -> j28 in j16.conf.
# J28 (2026-11-12) = J27 + exact small matmuls up to 16 rows (prod-j28/kp_mm_stagger_hook.py, DSV4_KP_MM_MAX_M=16 POLICY=rows16).
# Arm j16kx4: 59K ids + TF bitwise vs j16ai1, c4 outputs identical to J27; c3 real 42.5 -> 45.5, bench c4 75.5 -> 78.9.
# Rollback: j28 -> j27 in j16.conf.
# J27 (2026-11-12) = J26 + CUDA graphs for 12 and 16 rows (c3/c4 decode steps were eager). Arm j16kx3: 59K ids +
# teacher-forced bitwise vs j16ai1; c3 real 32.0 -> 42.5 tok/s total; bench c4 58.3 -> 75.5. Rollback: j27 -> j26 in j16.conf.
# J26 (2026-11-12) = J25 + exact fast lm_head for target AND draft (DSV4_KP_LMHEAD_SEQ=1, prod-j26/: kp_mm_seq reproduces
# the rocBLAS BF16-out kernel order bit for bit, 7.6 -> 0.8 ms per call). Self-checks its first 16 eager calls against F.linear.
# Qualified arm j16kx2: 59K ids identical + teacher-forced bitwise vs j16ai1; real-prompt decode 22.4 -> 25.5 tok/s.
# Rollback to J25: j26 -> j25 in ~/.config/systemd/user/dsv4-c2.service.d/j16.conf, daemon-reload, restart.
# --- J25 header follows:
# J25 = J24 + exact small-M BLAS replacement, user-approved 2026-11-11 23:28Z.
# Qualified first full-model arm j16kv4: both 59K IDs and TF logprob bits equal
# j16ai1; real decode 19.8 -> 22.4 tok/s, c1 bench 28.0 -> 31.1 tok/s.
# Three-cold-start qualification is NOT complete: user stopped repeats and
# explicitly requested production now, with further testing tomorrow.
# Rollback: restore prod-j25/j16.conf.j24-backup, daemon-reload, restart C2.
set -uo pipefail
/usr/bin/sha256sum -c /opt/deepseek-v41/kernels/prod-j36-register/MANIFEST.sha256 || exit 1
PORT=${PORT:-18320}
LOG=${LOG:-/opt/deepseek-v41/build-history/rocm10/phase-c2/logs/c2-j36-register.log}
P=/opt/deepseek-v41/archive/k160-register-a40
mkdir -p "$P/arm" "$P/cache/tmp" "$P/cache/triton" "$P/cache/vllm" "$P/cache/xdg" "$P/cache/torch-ext"
BOOT="$P/arm/boot-$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir -p "$BOOT/proofs"
cd /opt/deepseek-v41/model-storage/dsv4-j35-runtime || exit 1
env -i \
  CAMPAIGN_STACK=rocm101 \
  CAMPAIGN_TREE=/opt/deepseek-v41/model-storage/dsv4-j35-runtime \
  DENSE_MTILE=32 \
  DSV4_CANONICAL_ATTN_TP_REDUCE=1 \
  DSV4_CANONICAL_MOE_TP_REDUCE=1 \
  DSV4_REQUIRE_CORRECTNESS_HOOKS=0 \
  DSV4_KP_LMHEAD_SEQ=1 DSV4_KP_LMHEAD_SEQ_SELFCHECK=16 \
  DSV4_KP_MM_STAGGER=1 \
  DSV4_KP_MM_MAX_M=16 DSV4_KP_MM_POLICY=rows16 DSV4_KP_ATTN_BATCHED=1 \
  DSV4_KP_MM_SELFCHECK=3 \
  DSV4_KP_FQ_LIB=2 \
  DSV4_KP_FQ_VARIANT=2 \
  DSV4_KP_FUSED_QDQ=1 \
  DSV4_KP_SHM_REDUCE=1 DSV4_KP_SHM_RS=2 DSV4_KP_DENSE_ROWS=1 DSV4_KP_DENSE_CHUNK_ROWS=128 DSV4_KP_SHM_GPU=1 DSV4_KP_SHM_ROWS=0 DSV4_KP_GRED_MAX_ROWS=64 DSV4_KP_GRED_GRAPH=1 \
  DSV4_KP_TILED_SPLITK=1 \
  DSV4_SINGLE_QUERY_NATIVE_DECODE=1 \
  DSV4_SPLITK_LIBRARY=/opt/deepseek-v41/splitk/build/prototype0a/dsv4_splitk_prototype0a.so \
  DSV4_SPLITK_LIBRARY_SHA256=a0f754a5804d5f5e9c703e3c4fd0b39e03dbcfa643f4a47f5ad9d1ec3f500eb5 \
  DSV4_SPLITK_SELECTIVE=1 \
  DSV4_SPLITK_SELECTIVE_TOKENS=64 \
  DSV4_STAGEH_TP_SCOPE_GUARD=1 \
  DSV4_STAGEH_TP_SCOPE_GUARD_LOG=0 \
  DSV4_STAGEJ15_INDEXER_FLATTEN=1 \
  DSV4_STAGEJ15_SCOPE_FIX=1 \
  DSV4_STAGEJ18_NORM_BI=1 \
  DSV4_STAGEJ_GRAPH=1 \
  DSV4_STAGEJ_GRAPH_PATCHES=both \
  DS_WIDTH=0 \
  EAGER=1 \
  FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE \
  GPU_MAX_HW_QUEUES=2 \
  HF_HUB_OFFLINE=1 \
  HIP_PATH=/opt/deepseek-v41/venv/lib/python3.12/site-packages/_rocm_sdk_devel \
  HIP_ROOT_DIR=/opt/deepseek-v41/venv/lib/python3.12/site-packages/_rocm_sdk_devel \
  HIP_VISIBLE_DEVICES=0,1,2,3 \
  HSA_FORCE_FINE_GRAIN_PCIE=1 \
  LD_LIBRARY_PATH=/opt/deepseek-v41/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib:/opt/deepseek-v41/venv/lib/python3.12/site-packages/_rocm_sdk_libraries/lib:/opt/deepseek-v41/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib:/opt/deepseek-v41/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib/host-math/lib:/opt/deepseek-v41/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib/rocm_sysdeps/lib:/opt/deepseek-v41/venv/lib/python3.12/site-packages/torch/lib \
  MHC_FIXED=1 \
  MTILE16=0 \
  NCCL_DEBUG=WARN \
  NCCL_ALGO=Ring \
  NCCL_P2P_DISABLE=1 \
  NCCL_P2P_LEVEL=pxb \
  NCCL_PROTO=Simple \
  OMP_NUM_THREADS=4 \
  PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/games:/usr/local/games:/snap/bin:/snap/bin \
  PREFIX_FLAG=no-enable-prefix-caching \
  PYTHONDONTWRITEBYTECODE=1 \
  PYTHONFAULTHANDLER=1 \
  DSV4_KP_SHARDQ=1 DSV4_KP_SHARDQ_GATHER=a2a DSV4_KP_SHARDQ_FAST=1 DSV4_KP_SHARDQ_SELFCHECK=0 KP_A2A_KEY=k160-register-a40 KP_A2A_LIB=/opt/deepseek-v41/kernels/prod-j35/kp_a2a_a1.so \
  SPT_NOENV=1 DSV4_KP_DENSE_2D=0 DSV4_HC_HEAD_DETERMINISTIC=0 DSV4_KP_POST_CAPTURE_EMPTY_CACHE=0 DSV4_KP_PROFILE16=0 DSV4_KP_LEDGER16=0 DSV4_KP_CENSUS16=0 DSV4_LP_OBSERVER=0 DSV4_KP_PROFILE=0 DSV4_KP_CENSUS=0 DSV4_KP_MM_REGISTER=1 DSV4_K160_DENSE2D=1 DSV4_K160_PROOF_DIR=/opt/deepseek-v41/kernels/k160-20261115/register-a40/worker-proofs PYTHONPATH=/opt/deepseek-v41/kernels/k160-20261115/release/site:/opt/deepseek-v41/kernels/prod-j36-register/hook:/opt/deepseek-v41/kernels/prod-j35:/opt/deepseek-v41/kernels/prod-j34/hook:/opt/deepseek-v41/kernels/prod-j34:/opt/deepseek-v41/kernels/prod-j33:/opt/deepseek-v41/kernels/prod-j32:/opt/deepseek-v41/kernels/prod-j31:/opt/deepseek-v41/kernels/prod-j30:/opt/deepseek-v41/kernels/prod-j29:/opt/deepseek-v41/kernels/prod-j28:/opt/deepseek-v41/kernels/prod-j26:/opt/deepseek-v41/kernels/prod-j25:/opt/deepseek-v41/kernels/prod-j24:/opt/deepseek-v41/splitk/stagej19_fix3sel_hook:/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-recovery-20261027/fast-correct-dspark-20261104:/opt/deepseek-v41/splitk:/opt/deepseek-v41/historical-projects/dsv4-fast-correct-dspark-20261104:/opt/deepseek-v41/model-storage/dsv4-j35-runtime \
  RCCL_MSCCL_ENABLE=0 \
  RCCL_P2P_BATCH_ENABLE=1 \
  RCCL_P2P_NET_DISABLE=1 \
  ROCM_HOME=/opt/deepseek-v41/venv/lib/python3.12/site-packages/_rocm_sdk_devel \
  ROCM_PATH=/opt/deepseek-v41/venv/lib/python3.12/site-packages/_rocm_sdk_devel \
  ROCM_SDK_ROOT=/opt/deepseek-v41/venv/lib/python3.12/site-packages/_rocm_sdk_devel \
  TOKENIZERS_PARALLELISM=false \
  TORCH_BLAS_PREFER_HIPBLASLT=0 \
  TRANSFORMERS_OFFLINE=1 \
  VLLM_BATCH_INVARIANT=0 \
  VLLM_DISABLE_COMPILE_CACHE=1 \
  VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1 \
  VLLM_DSV4_BF16_REFERENCE_ACTIVATION=0 \
  VLLM_DSV4_BF16_REFERENCE_INPUT_PROJ=0 \
  VLLM_DSV4_CANONICAL_DECODE_INDICES=1 \
  VLLM_DSV4_CANONICAL_PREFILL_INDICES=1 \
  VLLM_DSV4_DENSE_MTILE16=0 \
  VLLM_DSV4_DETERMINISTIC_TOPK=1 \
  VLLM_DSV4_DSPARK_FULL_DRAFT=0 \
  VLLM_DSV4_GENERIC_DENSE_BF16_FAST=1 \
  VLLM_DSV4_GENERIC_DENSE_BF16_REFERENCE=0 \
  VLLM_DSV4_INDEXER_PREFILL_STABLE_TOPK=0 \
  VLLM_DSV4_MHC_POST_STRICT_FP32=1 \
  VLLM_DSV4_MHC_PRE_NATIVE_SPLITK=1 \
  VLLM_DSV4_MOE_DETERMINISTIC_KCHUNK=1 \
  VLLM_DSV4_MOE_DETERMINISTIC_SPLITK=1 \
  VLLM_DSV4_MOE_FP32_REDUCE=0 \
  VLLM_DSV4_SHARED_EXPERT_BF16_FAST=1 \
  VLLM_DSV4_SHARED_EXPERT_BF16_REFERENCE=0 \
  VLLM_DSV4_WO_A_BF16_FAST=1 \
  VLLM_DSV4_WO_B_DETERMINISTIC_GATHER=1 \
  VLLM_DSV4_WO_B_EAGER_REDUCE=1 \
  VLLM_DSV4_WO_B_FP32_REDUCE=1 \
  VLLM_DSV4_WO_B_REDUCE_MODE=plain_fp32 \
  VLLM_FORCE_CUSTOM_ALL_REDUCE=0 \
  VLLM_LOGGING_LEVEL=WARNING \
  VLLM_RDNA2_DENSE_BF16_REFERENCE=0 \
  VLLM_RDNA2_MOE_BF16_REFERENCE=0 \
  VLLM_RDNA2_MOE_FP8_DOT=1 \
  VLLM_RDNA_AR=0 \
  VLLM_RDNA_AR_MAX_KB=64 \
  VLLM_RDNA_AR_ONESHOT_KB=64 \
  VLLM_RDNA_FORCE_FP16=0 \
  VLLM_RDNA_LOGITS_ALLREDUCE_GATHER=1 \
  VLLM_RDNA_PHASE_TIMING=0 \
  VLLM_ROCM_USE_AITER=0 \
  VLLM_ROCM_USE_AITER_MOE=0 \
  VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=0 \
  VLLM_TRACE_FUNCTION=0 \
  VLLM_TUNED_CONFIG_FOLDER=/opt/deepseek-v41/archive/dsv4-topk-tie-20261103/tuned-moe \
  VLLM_USE_AOT_COMPILE=0 \
  VLLM_USE_BREAKABLE_CUDAGRAPH=1 \
  VLLM_USE_V2_MODEL_RUNNER=1 \
  VLLM_WORKER_MULTIPROC_METHOD=spawn \
  HOME=/opt/deepseek-v41/host USER=m LANG=C.UTF-8 PORT="$PORT" \
  ARM_OUT=/opt/deepseek-v41/kernels/k160-20261115/register-a40 DSV4_CORRECTNESS_PROOF_DIR="$BOOT/proofs" \
  TMPDIR="$P/cache/tmp" TRITON_CACHE_DIR="$P/cache/triton" VLLM_CACHE_ROOT="$P/cache/vllm" XDG_CACHE_HOME="$P/cache/xdg" TORCH_EXTENSIONS_DIR="$P/cache/torch-ext" \
  /opt/deepseek-v41/venv/bin/python -m vllm.entrypoints.cli.main serve --model /opt/deepseek-v41/model-storage/models/DeepSeek-V4-Flash-0731-REAP-K160 --served-model-name dsv4-flash --host 127.0.0.1 --tensor-parallel-size 4 --dtype bfloat16 --max-model-len 204800 --max-num-seqs 4 --max-num-batched-tokens 512 --gpu-memory-utilization 0.95 --kv-cache-memory-bytes 3000000000 --language-model-only --skip-mm-profiling --trust-remote-code --enable-expert-parallel --kv-cache-dtype fp8 --enable-prefix-caching --compilation-config '{"cudagraph_mode": "PIECEWISE", "cudagraph_capture_sizes": [1, 2, 4, 8, 12, 16]}' --port "$PORT" --speculative-config '{"method": "dspark", "num_speculative_tokens": 3}' --enable-auto-tool-choice --tool-call-parser deepseek_v4 --reasoning-parser deepseek_v4 --decode-stall-budget-ms 3000 --decode-time-share 0.35 >>"$LOG" 2>&1
