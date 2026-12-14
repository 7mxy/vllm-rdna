#!/usr/bin/env bash
set -euo pipefail

IMAGE_TAG="${IMAGE_TAG:-local/llama.cpp-dsv4-v620-rocm:gfx1030-rdna2mmq-tunable-20260812}"
MODEL_DIR="${MODEL_DIR:-/opt/deepseek-v41/archive/benchmark-models/deepseek-v4-0731-unsloth-q3kxl/UD-Q3_K_XL}"
MODEL_FILE="${MODEL_FILE:-/models/DeepSeek-V4-Flash-0731-UD-Q3_K_XL-00001-of-00004.gguf}"
PROMPT_FILE="${PROMPT_FILE:-prompts/security-prefill-6723.txt}"
OUT_ROOT="${OUT_ROOT:-results/mmq-tunable-sweep/$(date -u +%Y%m%dT%H%M%SZ)}"
PORT="${PORT:-18193}"
BASE_URL="http://127.0.0.1:${PORT}"
CONTAINER_NAME="${CONTAINER_NAME:-dsv4-mmq-tunable-sweep}"
ALLOW_GPU_CONTENTION="${ALLOW_GPU_CONTENTION:-0}"
REPEAT="${REPEAT:-3}"
N_PREDICT="${N_PREDICT:-32}"
PROFILES="${PROFILES:-all}"
PROMPT_REPEAT="${PROMPT_REPEAT:-1}"
TOPK_ARGSORT_LOG="${TOPK_ARGSORT_LOG:-0}"
TOPK_ARGSORT_LOG_LIMIT="${TOPK_ARGSORT_LOG_LIMIT:-64}"
FATTN_LOG="${FATTN_LOG:-0}"
FATTN_LOG_LIMIT="${FATTN_LOG_LIMIT:-64}"
SCHED_TRACE="${SCHED_TRACE:-0}"
SCHED_TRACE_EVERY="${SCHED_TRACE_EVERY:-1}"
SCHED_TRACE_DETAIL_LIMIT="${SCHED_TRACE_DETAIL_LIMIT:-32}"
SCHED_TRACE_EXPENSIVE_ONLY="${SCHED_TRACE_EXPENSIVE_ONLY:-1}"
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
CPY_TRANSPOSE_02="${CPY_TRANSPOSE_02:-0}"
CPY_TRANSPOSE_02_LOG="${CPY_TRANSPOSE_02_LOG:-0}"
CPY_TRANSPOSE_02_PROBE="${CPY_TRANSPOSE_02_PROBE:-}"
MOE_WEIGHTED_REDUCTION="${MOE_WEIGHTED_REDUCTION:-}"
PRESERVE_ON_FAIL="${PRESERVE_ON_FAIL:-0}"
CURRENT_OUT_DIR=""

if [ ! -f "${PROMPT_FILE}" ]; then
  echo "Prompt file not found: ${PROMPT_FILE}" >&2
  exit 1
fi

if [ ! -d "${MODEL_DIR}" ]; then
  echo "Model dir not found: ${MODEL_DIR}" >&2
  exit 1
fi

if [ "${ALLOW_GPU_CONTENTION}" != "1" ]; then
  used="$(rocm-smi --showmeminfo vram 2>/dev/null | awk '/Used Memory/ { if ($NF+0 > 1073741824) used=1 } END { print used+0 }')"
  if [ "${used}" != "0" ]; then
    echo "Refusing to start: V620 VRAM is already in use. Set ALLOW_GPU_CONTENTION=1 only in a dedicated test window." >&2
    rocm-smi --showmeminfo vram --showuse >&2 || true
    exit 1
  fi
fi

mkdir -p "${OUT_ROOT}"

cleanup() {
  local status="$?"
  if [ "${status}" != "0" ] && [ -n "${CURRENT_OUT_DIR}" ]; then
    docker logs "${CONTAINER_NAME}" > "${CURRENT_OUT_DIR}/server-error.log" 2>&1 || true
    docker inspect "${CONTAINER_NAME}" > "${CURRENT_OUT_DIR}/container-inspect.json" 2>&1 || true
    if [ "${PRESERVE_ON_FAIL}" = "1" ]; then
      echo "Preserving failed container ${CONTAINER_NAME}; remove it manually after inspection." >&2
      return
    fi
  fi
  docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

run_profile() {
  local name="$1"
  local ctx="$2"
  local ngl="$3"
  local graphs="$4"
  local scale="$5"
  local min="$6"
  local force="$7"
  local disable="$8"

  local out_dir="${OUT_ROOT}/${name}"
  mkdir -p "${out_dir}"
  CURRENT_OUT_DIR="${out_dir}"
  cleanup

  env_args=(
    -e HSA_OVERRIDE_GFX_VERSION=10.3.0
    -e CUDA_SCALE_LAUNCH_QUEUES=4x
    -e "GGML_CUDA_MMQ_MOE_NCOLS_SCALE=${scale}"
    -e "GGML_CUDA_MMQ_MOE_NCOLS_MIN=${min}"
    -e "GGML_CUDA_MMQ_MOE_NCOLS_FORCE=${force}"
    -e "GGML_CUDA_MMQ_MOE_NCOLS_DISABLE=${disable}"
  )
  if [ "${TOPK_ARGSORT_LOG}" != "0" ]; then
    env_args+=(
      -e GGML_CUDA_TOPK_ARGSORT_LOG=1
      -e "GGML_CUDA_TOPK_ARGSORT_LOG_LIMIT=${TOPK_ARGSORT_LOG_LIMIT}"
    )
  fi
  if [ "${FATTN_LOG}" != "0" ]; then
    env_args+=(
      -e GGML_CUDA_FATTN_LOG=1
      -e "GGML_CUDA_FATTN_LOG_LIMIT=${FATTN_LOG_LIMIT}"
    )
  fi
  if [ "${SCHED_TRACE}" != "0" ]; then
    env_args+=(
      -e GGML_SCHED_TRACE=1
      -e "GGML_SCHED_TRACE_EVERY=${SCHED_TRACE_EVERY}"
      -e "GGML_SCHED_TRACE_DETAIL_LIMIT=${SCHED_TRACE_DETAIL_LIMIT}"
      -e "GGML_SCHED_TRACE_EXPENSIVE_ONLY=${SCHED_TRACE_EXPENSIVE_ONLY}"
    )
    trace_args=(-lv 4)
  else
    trace_args=()
  fi
  if [ "${HIP_TOPK_LARGE}" != "0" ]; then
    env_args+=(-e GGML_HIP_TOPK_LARGE=1)
  fi
  if [ -n "${HIP_TOPK_LARGE_MAX_ROWS}" ]; then
    env_args+=(-e "GGML_HIP_TOPK_LARGE_MAX_ROWS=${HIP_TOPK_LARGE_MAX_ROWS}")
  fi
  if [ "${HIP_TOPK_LARGE_LOG}" != "0" ]; then
    env_args+=(
      -e GGML_HIP_TOPK_LARGE_LOG=1
      -e "GGML_HIP_TOPK_LARGE_LOG_LIMIT=${HIP_TOPK_LARGE_LOG_LIMIT}"
    )
  fi
  if [ -n "${HIP_GRAPH_DISABLE_AFTER_REUSE}" ]; then
    env_args+=(-e "GGML_HIP_GRAPH_DISABLE_AFTER_REUSE=${HIP_GRAPH_DISABLE_AFTER_REUSE}")
  fi
  if [ "${HIP_GRAPH_POLICY_LOG}" != "0" ]; then
    env_args+=(
      -e GGML_HIP_GRAPH_POLICY_LOG=1
      -e "GGML_HIP_GRAPH_POLICY_LOG_LIMIT=${HIP_GRAPH_POLICY_LOG_LIMIT}"
    )
  fi
  if [ -n "${LLAMA_GRAPH_REUSE_DISABLE_AFTER}" ]; then
    env_args+=(-e "LLAMA_GRAPH_REUSE_DISABLE_AFTER=${LLAMA_GRAPH_REUSE_DISABLE_AFTER}")
  fi
  if [ "${LLAMA_GRAPH_REUSE_LOG}" != "0" ]; then
    env_args+=(
      -e LLAMA_GRAPH_REUSE_LOG=1
      -e "LLAMA_GRAPH_REUSE_LOG_LIMIT=${LLAMA_GRAPH_REUSE_LOG_LIMIT}"
    )
  fi
  if [ "${graphs}" = "off" ]; then
    env_args+=(-e GGML_CUDA_DISABLE_GRAPHS=1)
  fi
  if [ "${CPY_TRANSPOSE_02}" != "0" ]; then
    env_args+=(-e GGML_CUDA_CPY_TRANSPOSE_02=1)
  fi
  if [ "${CPY_TRANSPOSE_02_LOG}" != "0" ]; then
    env_args+=(-e GGML_CUDA_CPY_TRANSPOSE_02_LOG=1)
  fi
  if [ -n "${CPY_TRANSPOSE_02_PROBE}" ]; then
    env_args+=(-e "GGML_CUDA_CPY_TRANSPOSE_02_PROBE=${CPY_TRANSPOSE_02_PROBE}")
  fi
  if [ -n "${MOE_WEIGHTED_REDUCTION}" ]; then
    env_args+=(-e "GGML_CUDA_MOE_WEIGHTED_REDUCTION=${MOE_WEIGHTED_REDUCTION}")
  fi

  docker run -d --name "${CONTAINER_NAME}" \
    --device /dev/kfd --device /dev/dri \
    --group-add video \
    --ipc host \
    --security-opt seccomp=unconfined \
    -p "${PORT}:8080" \
    "${env_args[@]}" \
    -v "${MODEL_DIR}:/models:ro" \
    "${IMAGE_TAG}" \
    -m "${MODEL_FILE}" \
    --host 0.0.0.0 \
    --port 8080 \
    -c "${ctx}" \
    -ngl "${ngl}" \
    -fa on \
    --cache-type-k q4_0 \
    --cache-type-v q4_0 \
    -b 512 \
    -ub 128 \
    -sm tensor \
    -ts 1,1,1,1 \
    "${trace_args[@]}" \
    --parallel 1 \
    --slots \
    --load-mode none \
    --fit off \
    --no-warmup > "${out_dir}/container.id"
  docker inspect "${CONTAINER_NAME}" > "${out_dir}/container-start.json" 2>&1 || true

  echo "Started ${name}; waiting for health..."
  for _ in $(seq 1 80); do
    if curl -fsS --max-time 2 "${BASE_URL}/health" >/dev/null 2>&1; then
      break
    fi
    sleep 10
  done
  curl -fsS --max-time 2 "${BASE_URL}/health" > "${out_dir}/health.json"
  docker logs "${CONTAINER_NAME}" > "${out_dir}/server-load.log" 2>&1 || true

  OUT_DIR="${out_dir}" \
    PROMPT_FILE="${PROMPT_FILE}" \
    PROMPT_REPEAT="${PROMPT_REPEAT}" \
    N_PREDICT="${N_PREDICT}" \
    REPEAT="${REPEAT}" \
    BASE_URL="${BASE_URL}" \
    ./scripts/bench-server-completion.sh | tee "${out_dir}/summary.jsonl"

  docker logs "${CONTAINER_NAME}" > "${out_dir}/server-final.log" 2>&1 || true
  cleanup
}

should_run_profile() {
  local name="$1"

  if [ "${PROFILES}" = "all" ]; then
    return 0
  fi

  case " ${PROFILES} " in
    *" ${name} "*) return 0 ;;
    *) return 1 ;;
  esac
}

maybe_run_profile() {
  local name="$1"
  shift

  if should_run_profile "${name}"; then
    run_profile "${name}" "$@"
  else
    echo "Skipping ${name}; PROFILES=${PROFILES}"
  fi
}

# Keep this sweep small enough to be useful in one test window.
maybe_run_profile 032k-scale2 32768 42 on 2 0 0 0
maybe_run_profile 096k-default 98304 42 on 1 0 0 0
maybe_run_profile 096k-scale2 98304 42 on 2 0 0 0
maybe_run_profile 159k-default 162816 42 off 1 0 0 0
maybe_run_profile 159k-scale2 162816 42 off 2 0 0 0
maybe_run_profile 159k-min64 162816 42 off 1 64 0 0
maybe_run_profile 159k-disable 162816 42 off 1 0 0 1
maybe_run_profile 200k-default 204800 41 on 1 0 0 0
maybe_run_profile 200k-scale2 204800 41 on 2 0 0 0

echo "Results: ${OUT_ROOT}"
