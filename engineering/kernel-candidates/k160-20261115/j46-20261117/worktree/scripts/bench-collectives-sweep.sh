#!/usr/bin/env bash
set -euo pipefail

IMAGE_TAG="${IMAGE_TAG:-local/llama.cpp-dsv4-v620-rocm:gfx1030-collectives-rccl-p2p-20260812}"
MODEL_DIR="${MODEL_DIR:-/opt/deepseek-v41/archive/benchmark-models/deepseek-v4-0731-unsloth-q3kxl/UD-Q3_K_XL}"
MODEL_FILE="${MODEL_FILE:-/models/DeepSeek-V4-Flash-0731-UD-Q3_K_XL-00001-of-00004.gguf}"
PROMPT_FILE="${PROMPT_FILE:-prompts/security-prefill-6723.txt}"
OUT_ROOT="${OUT_ROOT:-results/collectives-sweep/$(date -u +%Y%m%dT%H%M%SZ)}"
PORT="${PORT:-18194}"
BASE_URL="http://127.0.0.1:${PORT}"
CONTAINER_NAME="${CONTAINER_NAME:-dsv4-collectives-sweep}"
ALLOW_GPU_CONTENTION="${ALLOW_GPU_CONTENTION:-0}"
REPEAT="${REPEAT:-1}"
N_PREDICT="${N_PREDICT:-32}"
PROFILES="${PROFILES:-096k-meta 096k-rccl 096k-internal-small}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-900}"
MMQ_MOE_NCOLS_SCALE="${MMQ_MOE_NCOLS_SCALE:-2}"
HIP_TOPK_LARGE="${HIP_TOPK_LARGE:-0}"
HIP_TOPK_LARGE_MAX_ROWS="${HIP_TOPK_LARGE_MAX_ROWS:-}"
HIP_GRAPH_DISABLE_AFTER_REUSE="${HIP_GRAPH_DISABLE_AFTER_REUSE:-}"
LLAMA_GRAPH_REUSE_DISABLE_AFTER="${LLAMA_GRAPH_REUSE_DISABLE_AFTER:-}"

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
  docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

add_env_if_set() {
  local name="$1"
  local value="$2"

  if [ -n "${value}" ]; then
    env_args+=(-e "${name}=${value}")
  fi
}

run_profile() {
  local name="$1"
  local ctx="$2"
  local ngl="$3"
  local graphs="$4"
  local allreduce="$5"
  local ar_force="$6"
  local ar_min="$7"
  local ar_max="$8"
  local ar_log="$9"

  local out_dir="${OUT_ROOT}/${name}"
  mkdir -p "${out_dir}"
  cleanup

  env_args=(
    -e HSA_OVERRIDE_GFX_VERSION=10.3.0
    -e CUDA_SCALE_LAUNCH_QUEUES=4x
    -e "GGML_CUDA_MMQ_MOE_NCOLS_SCALE=${MMQ_MOE_NCOLS_SCALE}"
  )
  if [ "${graphs}" = "off" ]; then
    env_args+=(-e GGML_CUDA_DISABLE_GRAPHS=1)
  fi
  if [ "${HIP_TOPK_LARGE}" != "0" ]; then
    env_args+=(-e GGML_HIP_TOPK_LARGE=1)
  fi
  add_env_if_set GGML_HIP_TOPK_LARGE_MAX_ROWS "${HIP_TOPK_LARGE_MAX_ROWS}"
  add_env_if_set GGML_HIP_GRAPH_DISABLE_AFTER_REUSE "${HIP_GRAPH_DISABLE_AFTER_REUSE}"
  add_env_if_set LLAMA_GRAPH_REUSE_DISABLE_AFTER "${LLAMA_GRAPH_REUSE_DISABLE_AFTER}"
  add_env_if_set GGML_CUDA_ALLREDUCE "${allreduce}"
  add_env_if_set GGML_AR_HIP_FORCE "${ar_force}"
  add_env_if_set GGML_AR_HIP_MINSIZE "${ar_min}"
  add_env_if_set GGML_AR_HIP_MAXSIZE "${ar_max}"
  add_env_if_set GGML_AR_HIP_LOG "${ar_log}"

  {
    echo "image=${IMAGE_TAG}"
    echo "model_dir=${MODEL_DIR}"
    echo "model_file=${MODEL_FILE}"
    echo "prompt_file=${PROMPT_FILE}"
    echo "ctx=${ctx}"
    echo "ngl=${ngl}"
    echo "graphs=${graphs}"
    echo "allreduce=${allreduce:-auto}"
    echo "ar_force=${ar_force:-0}"
    echo "ar_min=${ar_min:-default}"
    echo "ar_max=${ar_max:-default}"
    echo "ar_log=${ar_log:-0}"
    echo "repeat=${REPEAT}"
    echo "n_predict=${N_PREDICT}"
  } > "${out_dir}/profile.env"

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
    --parallel 1 \
    --slots \
    --load-mode none \
    --fit off \
    --no-warmup > "${out_dir}/container.id"

  echo "Started ${name}; waiting for health..."
  local waited=0
  while [ "${waited}" -lt "${STARTUP_TIMEOUT}" ]; do
    if curl -fsS --max-time 2 "${BASE_URL}/health" >/dev/null 2>&1; then
      break
    fi
    if ! docker inspect -f '{{.State.Running}}' "${CONTAINER_NAME}" 2>/dev/null | grep -q true; then
      docker logs "${CONTAINER_NAME}" > "${out_dir}/server-load.log" 2>&1 || true
      echo "Container exited before health for ${name}" >&2
      return 1
    fi
    sleep 10
    waited=$((waited + 10))
  done
  if [ "${waited}" -ge "${STARTUP_TIMEOUT}" ]; then
    docker logs "${CONTAINER_NAME}" > "${out_dir}/server-load.log" 2>&1 || true
    echo "Timed out waiting for health for ${name}" >&2
    return 1
  fi

  curl -fsS --max-time 2 "${BASE_URL}/health" > "${out_dir}/health.json"
  docker logs "${CONTAINER_NAME}" > "${out_dir}/server-load.log" 2>&1 || true

  OUT_DIR="${out_dir}" \
    PROMPT_FILE="${PROMPT_FILE}" \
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

maybe_run_profile 032k-meta           32768 42 on  none     "" ""       ""       ""
maybe_run_profile 032k-rccl           32768 42 on  nccl     "" ""       ""       ""
maybe_run_profile 032k-internal-small 32768 42 off internal "" ""       524288   1
maybe_run_profile 032k-internal-8m    32768 42 off internal "" ""       8388608  1
maybe_run_profile 032k-internal-force 32768 42 off internal 1  ""       ""       1

maybe_run_profile 096k-meta           98304 42 on  none     "" ""       ""       ""
maybe_run_profile 096k-rccl           98304 42 on  nccl     "" ""       ""       ""
maybe_run_profile 096k-internal-small 98304 42 off internal "" ""       524288   1
maybe_run_profile 096k-internal-8m    98304 42 off internal "" ""       8388608  1
maybe_run_profile 096k-internal-force 98304 42 off internal 1  ""       ""       1

echo "Results: ${OUT_ROOT}"
