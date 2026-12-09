#!/usr/bin/env bash
# DeepSeek V4.1 Flash 1017 (GSQ-RCO IQ2_XS experts + Engram IQ4_NL) on 4x Radeon PRO V620 with vLLM.
# Production configuration as of 2026-12-05, exact mode. Run serve/shm_precheck.sh first.
#
# Required:
#   PYTHON         python of a venv where this vLLM tree is built for gfx1030 (ROCm wheels: torch + _rocm_sdk_*)
#   MODEL_DIR      hybrid model dir made by tools/make_iq_model.py (dense + router safetensors, kp_iq_manifest.json)
#   ENGRAM_IQ4     path of DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf (keep it on NVMe)
# Optional:
#   ENGRAM_MODE    auto (default: pinned if MemTotal >= 240 GiB, else nvme) | pinned | nvme
#   PORT (18320), MAXLEN (450560), TOPK_REPLAY (1 = exact ragged top-k replay), CACHE_DIR
#   DSV4_SPLITK_LIBRARY (+ DSV4_SPLITK_LIBRARY_SHA256): deterministic split-K MXFP4 library. It is not shipped here.
#                  Without it the K-chunked path is used. Our reference texts were captured with the library loaded.
# Host prerequisites: amdgpu no_system_mem_limit=Y, /dev/shm >= 110 GiB free, P2P off (NCCL_P2P_DISABLE=1 below).
# Kernel libraries are expected at the paths built by kernels/*/build*.py with the tags below (see ../README.md).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
KP=$(cd "$HERE/.." && pwd)
VLLM_TREE=$(cd "$KP/../.." && pwd)
: "${PYTHON:?set PYTHON}" "${MODEL_DIR:?set MODEL_DIR}" "${ENGRAM_IQ4:?set ENGRAM_IQ4}"
PORT=${PORT:-18320}
MAXLEN=${MAXLEN:-450560}
ENGRAM_MODE=${ENGRAM_MODE:-auto}
SITE=$("$PYTHON" -c 'import site; print(site.getsitepackages()[0])')
SDK=${ROCM_SDK_DEVEL:-$SITE/_rocm_sdk_devel}
if [ "$ENGRAM_MODE" = auto ]; then
  gib=$(awk '/MemTotal/{print int($2/1048576)}' /proc/meminfo)
  if [ "$gib" -ge 240 ]; then ENGRAM_MODE=pinned; else ENGRAM_MODE=nvme; fi
fi
if [ "$ENGRAM_MODE" = nvme ]; then
  ENGRAM_NVME_ENV=DSV4_KP_ENGRAM_NVME=1; PINPOOL_GB=2    # Engram rows read from NVMe on demand (~110 GB less RAM)
else
  ENGRAM_NVME_ENV=DSV4_KP_ENGRAM_NVME=0; PINPOOL_GB=28   # Engram table pinned in host RAM
fi
echo "[serve_v41] engram=$ENGRAM_MODE maxlen=$MAXLEN port=$PORT" >&2
B=$KP/kernels
CACHE=${CACHE_DIR:-$KP/.cache}
mkdir -p "$CACHE/tmp" "$CACHE/triton" "$CACHE/vllm" "$CACHE/xdg" "$CACHE/torch-ext"
cd "$VLLM_TREE"
exec env -i \
  PATH=/usr/local/bin:/usr/bin:/bin HOME="$HOME" LANG=C.UTF-8 \
  HIP_VISIBLE_DEVICES=0,1,2,3 HSA_FORCE_FINE_GRAIN_PCIE=1 GPU_MAX_HW_QUEUES=2 \
  HIP_PATH="$SDK" HIP_ROOT_DIR="$SDK" ROCM_HOME="$SDK" ROCM_PATH="$SDK" ROCM_SDK_ROOT="$SDK" \
  LD_LIBRARY_PATH="$SITE/_rocm_sdk_core/lib:$SITE/_rocm_sdk_libraries/lib:$SDK/lib:$SDK/lib/host-math/lib:$SDK/lib/rocm_sysdeps/lib:$SITE/torch/lib" \
  NCCL_DEBUG=WARN NCCL_ALGO=Ring NCCL_P2P_DISABLE=1 NCCL_P2P_LEVEL=pxb NCCL_PROTO=Simple \
  RCCL_MSCCL_ENABLE=0 RCCL_P2P_BATCH_ENABLE=1 RCCL_P2P_NET_DISABLE=1 \
  OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1 TOKENIZERS_PARALLELISM=false \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE TORCH_BLAS_PREFER_HIPBLASLT=0 \
  PYTORCH_TUNABLEOP_ENABLED=0 \
  TMPDIR="$CACHE/tmp" TRITON_CACHE_DIR="$CACHE/triton" VLLM_CACHE_ROOT="$CACHE/vllm" XDG_CACHE_HOME="$CACHE/xdg" TORCH_EXTENSIONS_DIR="$CACHE/torch-ext" \
  PYTHONPATH="$KP/hook:$VLLM_TREE" \
  VLLM_USE_BREAKABLE_CUDAGRAPH=1 VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_AOT_COMPILE=0 VLLM_DISABLE_COMPILE_CACHE=1 \
  VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_LOGGING_LEVEL=INFO VLLM_TRACE_FUNCTION=0 \
  VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1 VLLM_BATCH_INVARIANT=0 VLLM_FORCE_CUSTOM_ALL_REDUCE=0 \
  VLLM_ROCM_USE_AITER=0 VLLM_ROCM_USE_AITER_MOE=0 VLLM_RDNA_AR=0 VLLM_RDNA_AR_MAX_KB=64 VLLM_RDNA_AR_ONESHOT_KB=64 \
  VLLM_RDNA_FORCE_FP16=0 VLLM_RDNA_LOGITS_ALLREDUCE_GATHER=1 VLLM_RDNA_PHASE_TIMING=0 \
  VLLM_RDNA2_MOE_FP8_DOT=1 VLLM_RDNA2_MOE_DETERMINISTIC=1 VLLM_RDNA2_DENSE_BF16_REFERENCE=0 VLLM_RDNA2_MOE_BF16_REFERENCE=0 \
  VLLM_USE_RDNA2_MLA=1 VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=512 VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=0 \
  VLLM_TUNED_CONFIG_FOLDER="$VLLM_TREE/tuned-moe" \
  VLLM_DSV4_DETERMINISTIC_TOPK=1 VLLM_DSV4_CANONICAL_DECODE_INDICES=1 VLLM_DSV4_CANONICAL_PREFILL_INDICES=1 \
  VLLM_DSV4_INDEXER_PREFILL_STABLE_TOPK=0 VLLM_DSV4_DSPARK_FULL_DRAFT=0 VLLM_DSV4_DENSE_MTILE16=0 \
  VLLM_DSV4_MOE_DETERMINISTIC_KCHUNK=1 VLLM_DSV4_MOE_DETERMINISTIC_SPLITK=1 VLLM_DSV4_MOE_FP32_REDUCE=0 \
  VLLM_DSV4_MHC_POST_STRICT_FP32=1 VLLM_DSV4_MHC_PRE_NATIVE_SPLITK=1 \
  VLLM_DSV4_GENERIC_DENSE_BF16_FAST=1 VLLM_DSV4_GENERIC_DENSE_BF16_REFERENCE=0 \
  VLLM_DSV4_SHARED_EXPERT_BF16_FAST=1 VLLM_DSV4_SHARED_EXPERT_BF16_REFERENCE=0 VLLM_DSV4_WO_A_BF16_FAST=1 \
  VLLM_DSV4_BF16_REFERENCE_ACTIVATION=0 VLLM_DSV4_BF16_REFERENCE_INPUT_PROJ=0 \
  VLLM_DSV4_WO_B_DETERMINISTIC_GATHER=1 VLLM_DSV4_WO_B_EAGER_REDUCE=1 VLLM_DSV4_WO_B_FP32_REDUCE=1 VLLM_DSV4_WO_B_REDUCE_MODE=plain_fp32 \
  DSV4_SPLITK_WORKSPACE_BYTE_CAP=4294967296 \
  ${DSV4_SPLITK_LIBRARY:+DSV4_SPLITK_LIBRARY=$DSV4_SPLITK_LIBRARY} ${DSV4_SPLITK_LIBRARY_SHA256:+DSV4_SPLITK_LIBRARY_SHA256=$DSV4_SPLITK_LIBRARY_SHA256} \
  DSV4_KP_VLLM034=1 DSV4_KP_V41_RDNA_DECODE=1 DSV4_KP_IQ=1 DSV4_KP_IQ_DIR="$MODEL_DIR" DSV4_KP_ENGRAM_DIR="$MODEL_DIR" \
  DSV4_KP_IQ_LIB="$B/iq/build/k19/kp_iq_k19.so" DSV4_KP_IQ_ROUTE_LIB="$B/route/build/r4/kp_route_r4.so" \
  DSV4_KP_GEMV_LIB="$B/gemv/build/g5/kp_gemv_g5.so" DSV4_KP_MHC_LIB="$B/mhc/build/m1/kp_mhc_m1.so" \
  DSV4_KP_IDXK="$B/idxk/build/x1/kp_idx_x1.so" DSV4_KP_GRED_LIB="$B/gred/build/g2/kp_gred_g2.so" \
  KP_A2A_LIB="$B/a2a/build/a1/kp_a2a_a1.so" \
  DSV4_KP_ENGRAM_IQ4="$ENGRAM_IQ4" DSV4_KP_ENGRAM_PC=1 DSV4_KP_ENGRAM_PC_SELFCHECK=8 "$ENGRAM_NVME_ENV" \
  DSV4_KP_IQ_HOT_HIST="$KP/data/hist-iq1" DSV4_KP_IQ_HOT_PER_LAYER=50 DSV4_KP_IQ_LRU=21 DSV4_KP_IQ_LRU_POLICY=lfu \
  DSV4_KP_IQ_BALANCE=1 DSV4_KP_IQ_XCHG=1 DSV4_KP_IQ_BAL=1 DSV4_KP_IQ_H5=1 DSV4_KP_IQ_HS3=1 DSV4_KP_IQ_FUSED_ACT=1 \
  DSV4_KP_IQ_FUSED_QDQ=1 DSV4_KP_TILED_PREFILL=1 DSV4_KP_IQ_STREAM_LOAD=1 DSV4_KP_IQ_RELEASE_TEMPS=1 DSV4_KP_IQ_GROUP_CAP=1 \
  DSV4_KP_IQ_ROUTE=1 DSV4_KP_IQ_ROUTE2=1 DSV4_KP_IQ_COMBINE2=1 DSV4_KP_IQ_GRAPH_PROBE=0 DSV4_KP_IQ_DECODE_MMAX=16 \
  DSV4_KP_IQ_PREFILL_GEMM_MIN=0 DSV4_KP_IQ_VRAM_GB=14 DSV4_KP_IQ_SELFCHECK=4 \
  DSV4_KP_PINPOOL=1 DSV4_KP_PINPOOL_GB="$PINPOOL_GB" DSV4_KP_KEEP_HOST=0 DSV4_KP_HOTCOLD=0 \
  DSV4_KP_GEMV=1 DSV4_KP_GEMV_GATE=1 DSV4_KP_GEMV_MAX_ROWS=16 KP_GEMV_SPLITK=1 DSV4_KP_MHC=1 DSV4_KP_COMPMM=1 \
  DSV4_KP_V41_GRED=1 DSV4_KP_SHM_TIMEOUT_S=600 DSV4_KP_DMA_AR=1 DSV4_KP_DMA_AR_RS=0 DSV4_KP_P2P_AR=0 \
  DSV4_KP_AG=a2a DSV4_KP_AG_SELFCHECK=64 DSV4_KP_AG_SYNC=1 DSV4_KP_AG_VIA_GRED=1 DSV4_KP_RS_DETECT=8 KP_A2A_KEY="v41-$$" \
  DSV4_KP_IDXFIX=1 DSV4_KP_IDXFIX_TRIM=1 DSV4_KP_TOPK_FALLBACK=1 DSV4_KP_PREFILL_CHUNK_REQS=1 \
  DSV4_KP_V41_SHARDQ=0 DSV4_KP_REPLAY_FULL_TAIL=0 \
  DSV4_KP_DRAFT_MOE_REF=1 DSV4_KP_DRAFT_ALIGN_GLOBAL=1 DSV41_C1_TOPK_REPLAY="${TOPK_REPLAY:-1}" \
  "$PYTHON" -m vllm.entrypoints.cli.main serve \
    --model "$MODEL_DIR" --served-model-name dsv4-flash --host 127.0.0.1 --port "$PORT" \
    --tensor-parallel-size 4 --enable-expert-parallel --dtype bfloat16 \
    --max-model-len "$MAXLEN" --max-num-seqs 4 --max-num-batched-tokens 2048 --long-prefill-token-threshold 1024 \
    --gpu-memory-utilization 0.96 --kv-cache-dtype fp8 --language-model-only --skip-mm-profiling --trust-remote-code \
    --no-enable-prefix-caching --no-enable-extensible-kv-cache --cpu-offload-gb 0 --engram-config '{"cpu_offload": true}' \
    --reasoning-parser deepseek_v41 --enable-auto-tool-choice --tool-call-parser deepseek_v41 \
    --compilation-config '{"cudagraph_mode":"PIECEWISE","cudagraph_capture_sizes":[1,2,4,8,12,16]}' \
    --speculative-config '{"method":"dspark","num_speculative_tokens":3}'
