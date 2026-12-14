#!/usr/bin/env bash
# V4.1 1017 IQ2_XS-hybrid (GGUF experts via kp_v41_iq) — derived from serve_v41_tune.sh 2026-11-20.
# Was: V4.1 1017 REAP192 arm0 (step 0 correctness gate): eager, EP=4, UVA expert offload (--cpu-offload-gb), Engram page-cache,
# RCCL-free all_gather. Port ${PORT:-18321}. Never edit prod dirs.
set -uo pipefail
PORT=${PORT:-18321}; EP_FLAG=--enable-expert-parallel; [ "${NO_EP:-0}" = 1 ] && EP_FLAG=""; EXTRA_ARGS=${EXTRA_ARGS:-}; EAGER_FLAG=--enforce-eager; [ "${NO_EAGER:-0}" = 1 ] && EAGER_FLAG=""; OFFLOAD_GB=${OFFLOAD_GB:-14}; MAXLEN=${MAXLEN:-32768}
A=/opt/deepseek-v41/kernels/kp_v41/arm0; LOG=$A/out/serve.log; C=$A/cache; mkdir -p $C/tmp $C/triton $C/vllm $C/xdg $C/torch-ext
cd /opt/deepseek-v41/vllm-rdna || exit 1
env -i \
  DSV4_KP_IQ_ROUTE=${IQ_ROUTE:-0} ${IQ_ROUTE_LIB:+DSV4_KP_IQ_ROUTE_LIB=$IQ_ROUTE_LIB} DSV4_KP_IQ_GRAPH_PROBE=${IQ_GRAPH_PROBE:-0} DSV4_KP_IQ_GROUP_CAP=${IQ_GROUP_CAP:-0} \
  FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE \
  GPU_MAX_HW_QUEUES=2 \
  HF_HUB_OFFLINE=1 \
  HIP_PATH=/opt/deepseek-v41/venv/lib/python3.12/site-packages/_rocm_sdk_devel \
  HIP_ROOT_DIR=/opt/deepseek-v41/venv/lib/python3.12/site-packages/_rocm_sdk_devel \
  HIP_VISIBLE_DEVICES=0,1,2,3 \
  HSA_FORCE_FINE_GRAIN_PCIE=1 \
  LD_LIBRARY_PATH=/opt/deepseek-v41/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib:/opt/deepseek-v41/venv/lib/python3.12/site-packages/_rocm_sdk_libraries/lib:/opt/deepseek-v41/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib:/opt/deepseek-v41/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib/host-math/lib:/opt/deepseek-v41/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib/rocm_sysdeps/lib:/opt/deepseek-v41/venv/lib/python3.12/site-packages/torch/lib \
  NCCL_DEBUG=WARN \
  NCCL_ALGO=Ring \
  NCCL_P2P_DISABLE=1 \
  NCCL_P2P_LEVEL=pxb \
  NCCL_PROTO=Simple \
  OMP_NUM_THREADS=4 \
  PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/games:/usr/local/games:/snap/bin:/snap/bin \
  PYTHONDONTWRITEBYTECODE=1 \
  PYTHONFAULTHANDLER=1 \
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
  PYTHONPATH=$A/hook:/opt/deepseek-v41/splitk:/opt/deepseek-v41/vllm-rdna \
  DSV4_SPLITK_WORKSPACE_BYTE_CAP=${SPLITK_CAP:-3221225472} DSV4_SPLITK_LIBRARY=/opt/deepseek-v41/splitk/build/prototype0a/dsv4_splitk_prototype0a.so DSV4_SPLITK_LIBRARY_SHA256=a0f754a5804d5f5e9c703e3c4fd0b39e03dbcfa643f4a47f5ad9d1ec3f500eb5 \
  PYTORCH_TUNABLEOP_ENABLED=${TUNABLEOP:-0} PYTORCH_TUNABLEOP_TUNING=${TUNABLEOP_TUNING:-0} PYTORCH_TUNABLEOP_FILENAME=${TUNABLEOP_FILE:-/opt/deepseek-v41/kernels/kp_v41/arm0/tunableop/results%d.csv} PYTORCH_TUNABLEOP_VERBOSE=1 PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED=0 PYTORCH_TUNABLEOP_ROCBLAS_ENABLED=1 PYTORCH_TUNABLEOP_MAX_TUNING_DURATION_MS=${TUNABLEOP_MS:-30} \
  DSV4_KP_GEMV_LIB=${GEMV_LIB:-/opt/deepseek-v41/kernels/kp_v41/gemv/build/g1/kp_gemv_g1.so} DSV4_KP_GEMV_MAX_ROWS=${GEMV_MAX_ROWS:-8} DSV4_KP_TOPK_FALLBACK=${TOPK_FALLBACK:-1} DSV4_KP_MHC=${MHC:-0} DSV4_KP_GEMV=${GEMV:-0} DSV4_KP_V41_GRED=${GRED:-0} DSV4_KP_SHM_TIMEOUT_S=${GRED_TIMEOUT_S:-600} DSV4_KP_PINPOOL=${PINPOOL:-0} DSV4_KP_PINPOOL_GB=${PINPOOL_GB:-40} DSV4_KP_MOE_HIST=${MOE_HIST:-} DSV4_KP_HOTCOLD=${HOTCOLD:-0} DSV4_KP_HOT_PER_LAYER=${HOT_PER_LAYER:-28} DSV4_KP_HOT_HIST=${HOT_HIST:-} \
  DSV4_KP_AG=a2a DSV4_KP_AG_SELFCHECK=${AG_SELFCHECK:-64} DSV4_KP_AG_SYNC=${AG_SYNC:-1} DSV4_KP_AG_VIA_GRED=${AG_VIA_GRED:-0} DSV4_KP_RS_DETECT=${RS_DETECT:-8} KP_A2A_KEY=v41arm0-$$ \
  DSV4_KP_IQ=1 DSV4_KP_COMPMM=${COMPMM:-1} ${ENGRAM_IQ4:+DSV4_KP_ENGRAM_IQ4=$ENGRAM_IQ4} DSV4_KP_IQ_BALANCE=${IQ_BALANCE:-0} DSV4_KP_IQ_PREFILL_GEMM_MIN=${IQ_PGEMM:-0} ${IQ_HIST:+DSV4_KP_IQ_HIST=$IQ_HIST} ${IQ_HOT_HIST:+DSV4_KP_IQ_HOT_HIST=$IQ_HOT_HIST} DSV4_KP_IQ_HOT_PER_LAYER=${IQ_HOT:-0} DSV4_KP_IDXFIX=${IDXFIX:-1} ${IDXCAP:+DSV4_KP_IDXCAP=$IDXCAP} DSV4_KP_IQ_DIR=${MODEL_DIR:-/opt/deepseek-v41/model-storage/models/V41-IQ2XS-hybrid-local} DSV4_KP_IQ_LIB=${IQ_LIB:-/opt/deepseek-v41/kernels/kp_v41/iq2port/kern/build/k11/kp_iq_k11.so} DSV4_KP_IQ_VRAM_GB=${IQ_VRAM_GB:-14} DSV4_KP_IQ_SELFCHECK=${IQ_SELFCHECK:-4} DSV4_KP_KEEP_HOST=0 DSV4_KP_PINPOOL=${PINPOOL:-1} DSV4_KP_PINPOOL_GB=${PINPOOL_GB:-24} \
  ${FAST:+DSV4_KP_FAST=$FAST} ${FAST_EXPERTS_INT8:+DSV4_KP_FAST_EXPERTS_INT8=$FAST_EXPERTS_INT8} ${FAST_DENSE_Q8:+DSV4_KP_FAST_DENSE_Q8=$FAST_DENSE_Q8} ${FAST_Q8_BLOCK:+DSV4_KP_FAST_Q8_BLOCK=$FAST_Q8_BLOCK} ${FAST_EXACT_LAYERS:+DSV4_KP_FAST_EXACT_LAYERS=$FAST_EXACT_LAYERS} ${IQ_TIME:+DSV4_KP_IQ_TIME=1} DSV4_KP_DRAFT_MOE_REF=${DRAFT_MOE_REF:-1} ${LAUNCH_BLOCKING:+HIP_LAUNCH_BLOCKING=1 AMD_SERIALIZE_KERNEL=3} ${IDXK:+DSV4_KP_IDXK=$IDXK} ${LOGPROB_TRITON:+DSV4_KP_LOGPROB_TRITON=1} ${LAYERDUMP:+DSV4_KP_LAYERDUMP=$LAYERDUMP} DSV4_KP_VLLM034=1 ${REPLAY_WINDOW:+DSV4_KP_REPLAY_WINDOW=$REPLAY_WINDOW} VLLM_USE_RDNA2_MLA=1 DSV4_KP_V41_RDNA_DECODE=1 DSV4_KP_ENGRAM_PC=1 DSV4_KP_ENGRAM_PC_SELFCHECK=8 DSV4_KP_ENGRAM_DIR=${MODEL_DIR:-/opt/deepseek-v41/model-storage/models/V41-IQ2XS-hybrid-local} \
  VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_LOGGING_LEVEL=INFO HOME=/opt/deepseek-v41/host USER=m LANG=C.UTF-8 \
  TMPDIR=$C/tmp TRITON_CACHE_DIR=$C/triton VLLM_CACHE_ROOT=$C/vllm XDG_CACHE_HOME=$C/xdg TORCH_EXTENSIONS_DIR=$C/torch-ext \
  /opt/deepseek-v41/venv/bin/python -m vllm.entrypoints.cli.main serve \
    --model ${MODEL_DIR:-/opt/deepseek-v41/model-storage/models/V41-IQ2XS-hybrid-local} --served-model-name dsv4-flash \
    --host 127.0.0.1 --port $PORT --tensor-parallel-size 4 ${EP_FLAG} --dtype bfloat16 \
    --max-model-len $MAXLEN --max-num-seqs 4 --max-num-batched-tokens ${MNBT:-512} --gpu-memory-utilization ${GPU_UTIL:-0.93} \
    --kv-cache-dtype fp8 --language-model-only --skip-mm-profiling --trust-remote-code --no-enable-prefix-caching \
    $EAGER_FLAG --cpu-offload-gb $OFFLOAD_GB ${OFFLOAD_PARAMS:+--cpu-offload-params $OFFLOAD_PARAMS} --engram-config '{"cpu_offload": true}' \
    --reasoning-parser deepseek_v41 $EXTRA_ARGS >>"$LOG" 2>&1
