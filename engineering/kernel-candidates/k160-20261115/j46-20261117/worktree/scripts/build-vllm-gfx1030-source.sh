#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_ROOT="${FRAMEWORK_SRC_ROOT:-/opt/deepseek-v41/archive/framework-src}"
VLLM_REPO="${VLLM_REPO:-https://github.com/vllm-project/vllm.git}"
VLLM_REF="${VLLM_REF:-main}"
VLLM_DIR="${VLLM_DIR:-${SRC_ROOT}/vllm-gfx1030}"
IMAGE_TAG="${IMAGE_TAG:-local/vllm:gfx1030-source}"
BUILD_FA="${BUILD_FA:-0}"
BUILD_TRITON="${BUILD_TRITON:-1}"
FX_GFX_ARCHS="${FX_GFX_ARCHS:-gfx1030}"
ARG_PYTORCH_ROCM_ARCH="${ARG_PYTORCH_ROCM_ARCH:-gfx1030}"

mkdir -p "${SRC_ROOT}"

if [ ! -d "${VLLM_DIR}/.git" ]; then
  git clone "${VLLM_REPO}" "${VLLM_DIR}"
fi

if [ -n "$(git -C "${VLLM_DIR}" status --porcelain)" ]; then
  echo "Refusing to use dirty vLLM checkout: ${VLLM_DIR}" >&2
  echo "Set VLLM_DIR to a clean/fresh path if you want another source build." >&2
  exit 2
fi

git -C "${VLLM_DIR}" fetch --tags origin "${VLLM_REF}" || git -C "${VLLM_DIR}" fetch --tags origin
git -C "${VLLM_DIR}" checkout "${VLLM_REF}" || git -C "${VLLM_DIR}" checkout FETCH_HEAD
git -C "${VLLM_DIR}" submodule update --init --recursive

cat <<EOF
Building vLLM ROCm source image for V620/gfx1030
repo:  ${VLLM_REPO}
ref:   $(git -C "${VLLM_DIR}" rev-parse HEAD)
image: ${IMAGE_TAG}

Policy:
  - native gfx1030 build targets
  - BUILD_FA=0 to avoid CK flash-attention paths on RDNA2
  - AITER disabled for first import/serve probes
EOF

export GPU_TARGETS=gfx1030
export PYTORCH_ROCM_ARCH=gfx1030
export TORCH_ROCM_ARCH=gfx1030

docker_build_args=(
  --build-arg "ARG_PYTORCH_ROCM_ARCH=${ARG_PYTORCH_ROCM_ARCH}"
  --build-arg "PYTORCH_ROCM_ARCH=${ARG_PYTORCH_ROCM_ARCH}"
  --build-arg "GPU_TARGETS=gfx1030"
  --build-arg "BUILD_FA=${BUILD_FA}"
  --build-arg "BUILD_TRITON=${BUILD_TRITON}"
  --build-arg "FX_GFX_ARCHS=${FX_GFX_ARCHS}"
)

if [ -n "${FA_BRANCH:-}" ]; then
  docker_build_args+=(--build-arg "FA_BRANCH=${FA_BRANCH}")
fi

DOCKER_BUILDKIT=1 \
GPU_TARGETS=gfx1030 \
PYTORCH_ROCM_ARCH=gfx1030 \
TORCH_ROCM_ARCH=gfx1030 \
docker build \
  "${docker_build_args[@]}" \
  -t "${IMAGE_TAG}" \
  -f "${VLLM_DIR}/docker/Dockerfile.rocm" \
  "${VLLM_DIR}"

docker run --rm --entrypoint bash "${IMAGE_TAG}" -lc '
set -e
echo "vLLM image built. No model load performed."
python3 - <<PY
import importlib
for name in ("torch", "vllm"):
    mod = importlib.import_module(name)
    print(name, getattr(mod, "__version__", "ok"))
PY
'

cat <<EOF

Next no-model probe:
  source "${ROOT}/configs/gfx1030-generic-rdna2.env"
  PYTHON=python3 "${ROOT}/scripts/probe-vllm-sglang-routing.sh"

First model smoke must wait for an explicit GPU window.
EOF
