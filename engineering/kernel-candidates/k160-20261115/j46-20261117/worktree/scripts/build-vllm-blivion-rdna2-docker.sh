#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_ROOT="${SRC_ROOT:-/opt/deepseek-v41/archive/vllm-rdna2-work/src}"
VLLM_DIR="${VLLM_DIR:-${SRC_ROOT}/vllm-blivion-rdna2-extras}"
VLLM_REPO="${VLLM_REPO:-https://github.com/BlivionIaG/vllm.git}"
VLLM_REF="${VLLM_REF:-rdna2_extras}"
BASE_TAG="${BASE_TAG:-local/vllm-rdna2:gfx1030-blivion-rocm-base-20260821}"
IMAGE_TAG="${IMAGE_TAG:-local/vllm-rdna2:gfx1030-blivion-dsv4-20260821}"
BUILDX_BUILDER="${BUILDX_BUILDER:-vllm-nvme}"

docker_build_cmd=()
if [ -n "${BUILDX_BUILDER}" ] && docker buildx inspect "${BUILDX_BUILDER}" >/dev/null 2>&1; then
  docker_build_cmd=(docker buildx build --builder "${BUILDX_BUILDER}" --load)
  echo "Using Docker Buildx builder '${BUILDX_BUILDER}' for NVMe-backed build cache."
else
  docker_root="$(docker info --format '{{.DockerRootDir}}' 2>/dev/null || true)"
  if [ "${docker_root}" = "/var/lib/docker" ]; then
    cat >&2 <<EOF
WARNING: Buildx builder '${BUILDX_BUILDER}' is unavailable and Docker data-root is ${docker_root}.
This build will use the root disk for Docker layers/cache.

Recommended:
  ${ROOT}/scripts/setup-docker-buildkit-nvme.sh
EOF
  fi
  docker_build_cmd=(docker build)
fi

if [ "${ALLOW_DOCKER_ROOT_BUILD:-0}" != "1" ]; then
  cat >&2 <<EOF
Refusing to start the Blivion RDNA2 vLLM Docker build without ALLOW_DOCKER_ROOT_BUILD=1.

Why:
  - Docker data-root is currently /var/lib/docker on the root disk.
  - This builds a source PyTorch/ROCm base for gfx1030 and can be very large.
  - The live DeepSeek stack on 8094 should not be disrupted by Docker storage pressure.

When you want the build window, run:

  ALLOW_DOCKER_ROOT_BUILD=1 ${ROOT}/scripts/build-vllm-blivion-rdna2-docker.sh

Override IMAGE_TAG, BASE_TAG, SRC_ROOT, or VLLM_DIR if needed.
EOF
  exit 2
fi

mkdir -p "${SRC_ROOT}"

if [ ! -d "${VLLM_DIR}/.git" ]; then
  git clone --filter=blob:none --branch "${VLLM_REF}" "${VLLM_REPO}" "${VLLM_DIR}"
fi

git -C "${VLLM_DIR}" fetch --tags origin "${VLLM_REF}" || git -C "${VLLM_DIR}" fetch --tags origin
git -C "${VLLM_DIR}" checkout "${VLLM_REF}" || git -C "${VLLM_DIR}" checkout FETCH_HEAD
git -C "${VLLM_DIR}" pull --ff-only origin "${VLLM_REF}" || true

if [ -n "$(git -C "${VLLM_DIR}" status --porcelain)" ]; then
  echo "Refusing to build dirty Blivion vLLM checkout: ${VLLM_DIR}" >&2
  echo "Move it aside or set VLLM_DIR to a clean/fresh path." >&2
  exit 2
fi

export DOCKER_BUILDKIT=1
export GPU_TARGETS=gfx1030
export PYTORCH_ROCM_ARCH=gfx1030
export TORCH_ROCM_ARCH=gfx1030

if docker image inspect "${BASE_TAG}" >/dev/null 2>&1; then
  echo "Reusing existing ROCm base image: ${BASE_TAG}"
else
  "${docker_build_cmd[@]}" \
    --build-arg "PYTORCH_ROCM_ARCH=gfx1030" \
    --build-arg "ARG_PYTORCH_ROCM_ARCH=gfx1030" \
    --build-arg "GPU_TARGETS=gfx1030" \
    --build-arg "BUILD_AITER=0" \
    -f "${VLLM_DIR}/docker/Dockerfile.rocm_base" \
    -t "${BASE_TAG}" \
    "${VLLM_DIR}"
fi

echo "Building final vLLM image with the default Docker builder so the local base tag is visible: ${BASE_TAG}"
docker buildx build --builder default --load \
  --build-arg "BASE_IMAGE=${BASE_TAG}" \
  --build-arg "GPU_TARGETS=gfx1030" \
  --build-arg "PYTORCH_ROCM_ARCH=gfx1030" \
  --build-arg "ARG_PYTORCH_ROCM_ARCH=gfx1030" \
  --build-arg "BUILD_FA=0" \
  --build-arg "BUILD_TRITON=1" \
  --build-arg "max_jobs=${VLLM_MAX_JOBS:-16}" \
  --build-arg "NIC_BACKEND=none" \
  -f "${VLLM_DIR}/docker/Dockerfile.rocm" \
  -t "${IMAGE_TAG}" \
  "${VLLM_DIR}"

docker run --rm --device /dev/kfd --device /dev/dri \
  --group-add render --group-add video \
  -e HSA_OVERRIDE_GFX_VERSION=10.3.0 \
  --entrypoint bash "${IMAGE_TAG}" -lc '
python3 - <<PY
import importlib
for name in ("torch", "triton", "vllm"):
    mod = importlib.import_module(name)
    print(name, getattr(mod, "__version__", "ok"))
import torch
print("arch_list", torch.cuda.get_arch_list())
print("device", torch.cuda.get_device_properties(0).gcnArchName)
PY
'
