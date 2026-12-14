#!/usr/bin/env bash
set -euo pipefail

IMAGE_TAG="${IMAGE_TAG:-local/llama.cpp-dsv4-v620-rocm:gfx1030-20260809}"
MODEL="${MODEL:-/opt/deepseek-v41/archive/benchmark-models/deepseek-v4-0731-unsloth-q3kxl}"
NAME="${NAME:-dsv4-q3kxl-fit}"
PORT="${PORT:-18180}"
CTX="${CTX:-32768}"
BATCH="${BATCH:-512}"
UBATCH="${UBATCH:-128}"
N_GPU_LAYERS="${N_GPU_LAYERS:-44}"
TENSOR_SPLIT="${TENSOR_SPLIT:-10,11,10,13}"
SPLIT_MODE="${SPLIT_MODE:-layer}"
NO_MMAP="${NO_MMAP:-0}"
NO_WARMUP="${NO_WARMUP:-0}"
LOAD_MODE="${LOAD_MODE:-}"
FIT="${FIT:-}"
CUDA_SCALE_LAUNCH_QUEUES="${CUDA_SCALE_LAUNCH_QUEUES:-}"
GGML_CUDA_DISABLE_GRAPHS="${GGML_CUDA_DISABLE_GRAPHS:-}"
HIP_TOPK_LARGE="${HIP_TOPK_LARGE:-0}"
HIP_TOPK_LARGE_MAX_ROWS="${HIP_TOPK_LARGE_MAX_ROWS:-}"
HIP_TOPK_LARGE_LOG="${HIP_TOPK_LARGE_LOG:-0}"
HIP_TOPK_LARGE_LOG_LIMIT="${HIP_TOPK_LARGE_LOG_LIMIT:-64}"
HIP_GRAPH_DISABLE_AFTER_REUSE="${HIP_GRAPH_DISABLE_AFTER_REUSE:-}"
HIP_GRAPH_POLICY_LOG="${HIP_GRAPH_POLICY_LOG:-0}"
HIP_GRAPH_POLICY_LOG_LIMIT="${HIP_GRAPH_POLICY_LOG_LIMIT:-64}"
LLAMA_GRAPH_REUSE_DISABLE_AFTER="${LLAMA_GRAPH_REUSE_DISABLE_AFTER:-}"
LLAMA_GRAPH_REUSE_LOG="${LLAMA_GRAPH_REUSE_LOG:-0}"
LLAMA_GRAPH_REUSE_LOG_LIMIT="${LLAMA_GRAPH_REUSE_LOG_LIMIT:-64}"
MODEL_DRAFT="${MODEL_DRAFT:-}"
SPEC_TYPE="${SPEC_TYPE:-}"
SPEC_DRAFT_N_MAX="${SPEC_DRAFT_N_MAX:-}"
SPEC_DRAFT_P_MIN="${SPEC_DRAFT_P_MIN:-}"
SPEC_DRAFT_N_GPU_LAYERS="${SPEC_DRAFT_N_GPU_LAYERS:-}"
SPEC_DRAFT_DEVICE="${SPEC_DRAFT_DEVICE:-}"
SPEC_DRAFT_OVERRIDE_TENSORS="${SPEC_DRAFT_OVERRIDE_TENSORS:-}"
SPEC_DRAFT_CACHE_K="${SPEC_DRAFT_CACHE_K:-}"
SPEC_DRAFT_CACHE_V="${SPEC_DRAFT_CACHE_V:-}"
SPEC_DRAFT_BACKEND_SAMPLING="${SPEC_DRAFT_BACKEND_SAMPLING:-}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

OT_DEFAULT='blk\.9\.ffn_down.*=ROCm1,blk\.20\.ffn_(gate|up|gate_up|down).*=ROCm2,blk\.30\.ffn_(gate|gate_up|down).*=ROCm3,blk\.40\.ffn_down.*=CPU,blk\.41\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.42\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU,blk\.43\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU'
OVERRIDE_TENSORS="${OVERRIDE_TENSORS:-${OT_DEFAULT}}"
if [[ "${OVERRIDE_TENSORS}" == "none" ]]; then
  OVERRIDE_TENSORS=""
fi

if [[ -d "${MODEL}" ]]; then
  MODEL="$(find "${MODEL}" -maxdepth 2 -type f -name '*.gguf' | sort | head -n 1)"
fi

if [[ -z "${MODEL}" || ! -f "${MODEL}" ]]; then
  echo "MODEL must point to a GGUF file or directory containing one" >&2
  exit 2
fi

MODEL_DIR="$(dirname "${MODEL}")"
MODEL_FILE="$(basename "${MODEL}")"
DRAFT_MOUNT_ARGS=()
DRAFT_FILE=""
if [[ -n "${MODEL_DRAFT}" ]]; then
  if [[ -d "${MODEL_DRAFT}" ]]; then
    MODEL_DRAFT="$(find "${MODEL_DRAFT}" -maxdepth 2 -type f -name '*.gguf' | sort | head -n 1)"
  fi

  if [[ -z "${MODEL_DRAFT}" || ! -f "${MODEL_DRAFT}" ]]; then
    echo "MODEL_DRAFT must point to a GGUF file or directory containing one" >&2
    exit 2
  fi

  DRAFT_DIR="$(dirname "${MODEL_DRAFT}")"
  DRAFT_FILE="$(basename "${MODEL_DRAFT}")"
  DRAFT_MOUNT_ARGS=(-v "${DRAFT_DIR}:/draft:ro")
fi

args=(
  -m "/models/${MODEL_FILE}"
  --host 0.0.0.0
  --port 8080
  -c "${CTX}"
  -ngl "${N_GPU_LAYERS}"
  -fa on
  -b "${BATCH}"
  -ub "${UBATCH}"
  -sm "${SPLIT_MODE}"
  -ts "${TENSOR_SPLIT}"
  --parallel 1
  --slots
)

if [[ -n "${OVERRIDE_TENSORS}" ]]; then
  args+=(-ot "${OVERRIDE_TENSORS}")
fi

if [[ -n "${LOAD_MODE}" ]]; then
  args+=(--load-mode "${LOAD_MODE}")
elif [[ "${NO_MMAP}" == "1" ]]; then
  args+=(--no-mmap)
fi

if [[ -n "${FIT}" ]]; then
  args+=(--fit "${FIT}")
fi

if [[ "${NO_WARMUP}" == "1" ]]; then
  args+=(--no-warmup)
fi

if [[ -n "${MODEL_DRAFT}" ]]; then
  args+=(--model-draft "/draft/${DRAFT_FILE}")
fi

if [[ -n "${SPEC_TYPE}" ]]; then
  args+=(--spec-type "${SPEC_TYPE}")
fi

if [[ -n "${SPEC_DRAFT_N_MAX}" ]]; then
  args+=(--spec-draft-n-max "${SPEC_DRAFT_N_MAX}")
fi

if [[ -n "${SPEC_DRAFT_P_MIN}" ]]; then
  args+=(--spec-draft-p-min "${SPEC_DRAFT_P_MIN}")
fi

if [[ -n "${SPEC_DRAFT_N_GPU_LAYERS}" ]]; then
  args+=(--spec-draft-ngl "${SPEC_DRAFT_N_GPU_LAYERS}")
fi

if [[ -n "${SPEC_DRAFT_DEVICE}" ]]; then
  args+=(--spec-draft-device "${SPEC_DRAFT_DEVICE}")
fi

if [[ -n "${SPEC_DRAFT_OVERRIDE_TENSORS}" ]]; then
  args+=(--override-tensor-draft "${SPEC_DRAFT_OVERRIDE_TENSORS}")
fi

if [[ -n "${SPEC_DRAFT_CACHE_K}" ]]; then
  args+=(--cache-type-k-draft "${SPEC_DRAFT_CACHE_K}")
fi

if [[ -n "${SPEC_DRAFT_CACHE_V}" ]]; then
  args+=(--cache-type-v-draft "${SPEC_DRAFT_CACHE_V}")
fi

if [[ -n "${SPEC_DRAFT_BACKEND_SAMPLING}" ]]; then
  if [[ "${SPEC_DRAFT_BACKEND_SAMPLING}" == "0" ]]; then
    args+=(--no-spec-draft-backend-sampling)
  else
    args+=(--spec-draft-backend-sampling)
  fi
fi

if [[ -n "${EXTRA_ARGS}" ]]; then
  read -r -a extra_args <<< "${EXTRA_ARGS}"
  args+=("${extra_args[@]}")
fi

env_args=(-e HSA_OVERRIDE_GFX_VERSION=10.3.0)
if [[ -n "${CUDA_SCALE_LAUNCH_QUEUES}" ]]; then
  env_args+=(-e "CUDA_SCALE_LAUNCH_QUEUES=${CUDA_SCALE_LAUNCH_QUEUES}")
fi
if [[ -n "${GGML_CUDA_DISABLE_GRAPHS}" ]]; then
  env_args+=(-e "GGML_CUDA_DISABLE_GRAPHS=${GGML_CUDA_DISABLE_GRAPHS}")
fi
if [[ "${HIP_TOPK_LARGE}" != "0" ]]; then
  env_args+=(-e GGML_HIP_TOPK_LARGE=1)
fi
if [[ -n "${HIP_TOPK_LARGE_MAX_ROWS}" ]]; then
  env_args+=(-e "GGML_HIP_TOPK_LARGE_MAX_ROWS=${HIP_TOPK_LARGE_MAX_ROWS}")
fi
if [[ "${HIP_TOPK_LARGE_LOG}" != "0" ]]; then
  env_args+=(
    -e GGML_HIP_TOPK_LARGE_LOG=1
    -e "GGML_HIP_TOPK_LARGE_LOG_LIMIT=${HIP_TOPK_LARGE_LOG_LIMIT}"
  )
fi
if [[ -n "${HIP_GRAPH_DISABLE_AFTER_REUSE}" ]]; then
  env_args+=(-e "GGML_HIP_GRAPH_DISABLE_AFTER_REUSE=${HIP_GRAPH_DISABLE_AFTER_REUSE}")
fi
if [[ "${HIP_GRAPH_POLICY_LOG}" != "0" ]]; then
  env_args+=(
    -e GGML_HIP_GRAPH_POLICY_LOG=1
    -e "GGML_HIP_GRAPH_POLICY_LOG_LIMIT=${HIP_GRAPH_POLICY_LOG_LIMIT}"
  )
fi
if [[ -n "${LLAMA_GRAPH_REUSE_DISABLE_AFTER}" ]]; then
  env_args+=(-e "LLAMA_GRAPH_REUSE_DISABLE_AFTER=${LLAMA_GRAPH_REUSE_DISABLE_AFTER}")
fi
if [[ "${LLAMA_GRAPH_REUSE_LOG}" != "0" ]]; then
  env_args+=(
    -e LLAMA_GRAPH_REUSE_LOG=1
    -e "LLAMA_GRAPH_REUSE_LOG_LIMIT=${LLAMA_GRAPH_REUSE_LOG_LIMIT}"
  )
fi

docker rm -f "${NAME}" >/dev/null 2>&1 || true
docker run -d --name "${NAME}" \
  --device=/dev/kfd \
  --device=/dev/dri \
  --group-add video \
  --ipc=host \
  --security-opt seccomp=unconfined \
  "${env_args[@]}" \
  -v "${MODEL_DIR}:/models:ro" \
  "${DRAFT_MOUNT_ARGS[@]}" \
  -p "${PORT}:8080" \
  "${IMAGE_TAG}" "${args[@]}"

echo "server=http://127.0.0.1:${PORT}"
echo "container=${NAME}"
