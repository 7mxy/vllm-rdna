#!/usr/bin/env bash
set -euo pipefail

IMAGE_TAG="${IMAGE_TAG:-local/llama.cpp-dsv4-v620-rocm:gfx1030-20260809}"
MODEL="${MODEL:-/opt/deepseek-v41/archive/benchmark-models/deepseek-v4-0731-unsloth-q3kxl}"
OUT_DIR="${OUT_DIR:-results/$(date -u +%Y%m%dT%H%M%SZ)}"
BATCH="${BATCH:-512}"
UBATCH="${UBATCH:-128}"
N_GPU_LAYERS="${N_GPU_LAYERS:-999}"
N_CPU_MOE="${N_CPU_MOE:-0}"
THREADS="${THREADS:-16}"
REPETITIONS="${REPETITIONS:-1}"
PROMPT_TOKENS="${PROMPT_TOKENS:-2048}"
GEN_TOKENS="${GEN_TOKENS:-128}"
SPLIT_MODE="${SPLIT_MODE:-layer}"
TENSOR_SPLIT="${TENSOR_SPLIT:-1/1/1/1}"
FIT_TARGET="${FIT_TARGET:-}"
FIT_CTX="${FIT_CTX:-4096}"
VERBOSE="${VERBOSE:-0}"
LOAD_MODE="${LOAD_MODE:-}"
CUDA_SCALE_LAUNCH_QUEUES="${CUDA_SCALE_LAUNCH_QUEUES:-}"
GGML_CUDA_DISABLE_GRAPHS="${GGML_CUDA_DISABLE_GRAPHS:-}"
GGML_CUDA_MMQ_MOE_NCOLS_SCALE="${GGML_CUDA_MMQ_MOE_NCOLS_SCALE:-}"
GGML_HIP_GRAPH_DISABLE_AFTER_REUSE="${GGML_HIP_GRAPH_DISABLE_AFTER_REUSE:-}"
GGML_HIP_GRAPH_POLICY_LOG="${GGML_HIP_GRAPH_POLICY_LOG:-}"
GGML_HIP_GRAPH_POLICY_LOG_LIMIT="${GGML_HIP_GRAPH_POLICY_LOG_LIMIT:-}"
LLAMA_GRAPH_REUSE_DISABLE_AFTER="${LLAMA_GRAPH_REUSE_DISABLE_AFTER:-}"
LLAMA_GRAPH_REUSE_LOG="${LLAMA_GRAPH_REUSE_LOG:-}"
LLAMA_GRAPH_REUSE_LOG_LIMIT="${LLAMA_GRAPH_REUSE_LOG_LIMIT:-}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

if [[ -d "${MODEL}" ]]; then
  MODEL="$(find "${MODEL}" -maxdepth 2 -type f -name '*.gguf' | sort | head -n 1)"
fi

if [[ -z "${MODEL}" || ! -f "${MODEL}" ]]; then
  echo "MODEL must point to a GGUF file or directory containing one" >&2
  exit 2
fi

mkdir -p "${OUT_DIR}"
MODEL_DIR="$(dirname "${MODEL}")"
MODEL_FILE="$(basename "${MODEL}")"

{
  echo "image=${IMAGE_TAG}"
  echo "model=${MODEL}"
  echo "batch=${BATCH}"
  echo "ubatch=${UBATCH}"
  echo "ngl=${N_GPU_LAYERS}"
  echo "n_cpu_moe=${N_CPU_MOE}"
  echo "split_mode=${SPLIT_MODE}"
  echo "tensor_split=${TENSOR_SPLIT}"
  echo "fit_target=${FIT_TARGET:-off}"
  echo "fit_ctx=${FIT_CTX}"
  echo "prompt_tokens=${PROMPT_TOKENS}"
  echo "gen_tokens=${GEN_TOKENS}"
  echo "extra_args=${EXTRA_ARGS:-none}"
  echo "cuda_scale_launch_queues=${CUDA_SCALE_LAUNCH_QUEUES:-unset}"
  echo "ggml_cuda_disable_graphs=${GGML_CUDA_DISABLE_GRAPHS:-unset}"
  echo "ggml_cuda_mmq_moe_ncols_scale=${GGML_CUDA_MMQ_MOE_NCOLS_SCALE:-unset}"
  echo "ggml_hip_graph_disable_after_reuse=${GGML_HIP_GRAPH_DISABLE_AFTER_REUSE:-unset}"
  echo "started_at_utc=$(date -u --iso-8601=seconds)"
} | tee "${OUT_DIR}/run.env"

args=(
  -m "/models/${MODEL_FILE}"
  -ngl "${N_GPU_LAYERS}"
  -ncmoe "${N_CPU_MOE}"
  -fa on
  -b "${BATCH}"
  -ub "${UBATCH}"
  -sm "${SPLIT_MODE}"
  -ts "${TENSOR_SPLIT}"
  -t "${THREADS}"
  -r "${REPETITIONS}"
  -p "${PROMPT_TOKENS}"
  -n "${GEN_TOKENS}"
)

if [[ -n "${FIT_TARGET}" ]]; then
  args+=(-fitt "${FIT_TARGET}" -fitc "${FIT_CTX}")
fi

if [[ "${VERBOSE}" == "1" ]]; then
  args+=(-v)
fi

if [[ -n "${LOAD_MODE}" ]]; then
  args+=(--load-mode "${LOAD_MODE}")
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
if [[ -n "${GGML_CUDA_MMQ_MOE_NCOLS_SCALE}" ]]; then
  env_args+=(-e "GGML_CUDA_MMQ_MOE_NCOLS_SCALE=${GGML_CUDA_MMQ_MOE_NCOLS_SCALE}")
fi
if [[ -n "${GGML_HIP_GRAPH_DISABLE_AFTER_REUSE}" ]]; then
  env_args+=(-e "GGML_HIP_GRAPH_DISABLE_AFTER_REUSE=${GGML_HIP_GRAPH_DISABLE_AFTER_REUSE}")
fi
if [[ -n "${GGML_HIP_GRAPH_POLICY_LOG}" ]]; then
  env_args+=(-e "GGML_HIP_GRAPH_POLICY_LOG=${GGML_HIP_GRAPH_POLICY_LOG}")
fi
if [[ -n "${GGML_HIP_GRAPH_POLICY_LOG_LIMIT}" ]]; then
  env_args+=(-e "GGML_HIP_GRAPH_POLICY_LOG_LIMIT=${GGML_HIP_GRAPH_POLICY_LOG_LIMIT}")
fi
if [[ -n "${LLAMA_GRAPH_REUSE_DISABLE_AFTER}" ]]; then
  env_args+=(-e "LLAMA_GRAPH_REUSE_DISABLE_AFTER=${LLAMA_GRAPH_REUSE_DISABLE_AFTER}")
fi
if [[ -n "${LLAMA_GRAPH_REUSE_LOG}" ]]; then
  env_args+=(-e "LLAMA_GRAPH_REUSE_LOG=${LLAMA_GRAPH_REUSE_LOG}")
fi
if [[ -n "${LLAMA_GRAPH_REUSE_LOG_LIMIT}" ]]; then
  env_args+=(-e "LLAMA_GRAPH_REUSE_LOG_LIMIT=${LLAMA_GRAPH_REUSE_LOG_LIMIT}")
fi

docker run --rm \
  --device=/dev/kfd \
  --device=/dev/dri \
  --group-add video \
  --ipc=host \
  --security-opt seccomp=unconfined \
  "${env_args[@]}" \
  -v "${MODEL_DIR}:/models:ro" \
  --entrypoint /opt/llama.cpp/build/bin/llama-bench \
  "${IMAGE_TAG}" "${args[@]}" \
    2>&1 | tee "${OUT_DIR}/llama-bench.log"

grep -E '^[|].*[0-9]+\\.[0-9]+.*t/s' "${OUT_DIR}/llama-bench.log" > "${OUT_DIR}/llama-bench-table.md" || true
echo "finished_at_utc=$(date -u --iso-8601=seconds)" | tee -a "${OUT_DIR}/run.env"
