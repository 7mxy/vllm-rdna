#!/usr/bin/env bash
set -euo pipefail

IMAGE_TAG="${IMAGE_TAG:-local/llama.cpp-dsv4-v620-rocm:gfx1030-lid-transpose02-20260812}"
MODEL_DIR="${MODEL_DIR:-/opt/deepseek-v41/archive/benchmark-models/deepseek-v4-0731-unsloth-q3kxl/UD-Q3_K_XL}"
MODEL_FILE="${MODEL_FILE:-/models/DeepSeek-V4-Flash-0731-UD-Q3_K_XL-00001-of-00004.gguf}"
PROMPT_FILE="${PROMPT_FILE:-prompts/security-prefill-6723.txt}"
OUT_ROOT="${OUT_ROOT:-results/transpose02-sweep/$(date -u +%Y%m%dT%H%M%SZ)}"
PORT="${PORT:-18194}"
BASE_URL="http://127.0.0.1:${PORT}"
CONTAINER_NAME="${CONTAINER_NAME:-dsv4-transpose02-sweep}"
ALLOW_GPU_CONTENTION="${ALLOW_GPU_CONTENTION:-0}"
REPEAT="${REPEAT:-3}"
N_PREDICT="${N_PREDICT:-32}"
PROFILES="${PROFILES:-all}"
TRANSPOSE02_PROBE="${TRANSPOSE02_PROBE:-0}"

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

run_profile() {
  local name="$1"
  local ctx="$2"
  local ngl="$3"
  local graphs="$4"
  local transpose02="$5"

  if ! should_run_profile "${name}"; then
    echo "Skipping ${name}; PROFILES=${PROFILES}"
    return 0
  fi

  local out_dir="${OUT_ROOT}/${name}"
  mkdir -p "${out_dir}"
  cleanup

  env_args=(
    -e HSA_OVERRIDE_GFX_VERSION=10.3.0
    -e CUDA_SCALE_LAUNCH_QUEUES=4x
    -e GGML_CUDA_MMQ_MOE_NCOLS_SCALE=2
  )
  if [ "${graphs}" = "off" ]; then
    env_args+=(-e GGML_CUDA_DISABLE_GRAPHS=1)
  fi
  if [ "${transpose02}" = "on" ]; then
    env_args+=(-e GGML_CUDA_CPY_TRANSPOSE_02=1 -e GGML_CUDA_CPY_TRANSPOSE_02_LOG=1)
    if [ "${TRANSPOSE02_PROBE}" != "0" ]; then
      env_args+=(-e "GGML_CUDA_CPY_TRANSPOSE_02_PROBE=${TRANSPOSE02_PROBE}")
    fi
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
    --parallel 1 \
    --slots \
    --load-mode none \
    --fit off \
    --no-warmup > "${out_dir}/container.id"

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
    N_PREDICT="${N_PREDICT}" \
    REPEAT="${REPEAT}" \
    BASE_URL="${BASE_URL}" \
    ./scripts/bench-server-completion.sh | tee "${out_dir}/summary.jsonl"

  docker logs "${CONTAINER_NAME}" > "${out_dir}/server-final.log" 2>&1 || true
  cleanup
}

run_profile 032k-off 32768 42 on off
run_profile 032k-on 32768 42 on on
run_profile 096k-off 98304 42 on off
run_profile 096k-on 98304 42 on on

echo "Results: ${OUT_ROOT}"
