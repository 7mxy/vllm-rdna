#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_ROOT="${SRC_ROOT:-/opt/deepseek-v41/archive/vllm-rdna2-work/src}"
VLLM_DIR="${VLLM_DIR:-${SRC_ROOT}/vllm-rdna2-full}"
RECIPE_DIR="${RECIPE_DIR:-${SRC_ROOT}/vllm-rdna2-recipe-full}"
VLLM_REPO="${VLLM_REPO:-https://github.com/vllm-project/vllm.git}"
VLLM_REF="${VLLM_REF:-v0.27.1}"
RECIPE_REPO="${RECIPE_REPO:-https://github.com/leapdragon/vllm-rdna2-recipe.git}"
RECIPE_REF="${RECIPE_REF:-main}"
BASE_TAG="${BASE_TAG:-local/vllm-rdna2:gfx1030-rocm-base-20260821}"
IMAGE_TAG="${IMAGE_TAG:-local/vllm-rdna2:gfx1030-qwen-deepseek-full-20260821}"
BUILDX_BUILDER="${BUILDX_BUILDER:-vllm-nvme}"

docker_build_cmd=()
if [ -n "${BUILDX_BUILDER}" ] && docker buildx inspect "${BUILDX_BUILDER}" >/dev/null 2>&1; then
  docker_build_cmd=(docker buildx build --builder "${BUILDX_BUILDER}" --load)
  echo "Using Docker Buildx builder '${BUILDX_BUILDER}' for NVMe-backed build cache."
else
  docker_root="$(docker info --format '{{.DockerRootDir}}' 2>/dev/null || true)"
  cat >&2 <<EOF
WARNING: Buildx builder '${BUILDX_BUILDER}' is unavailable and Docker data-root is ${docker_root}.
This build will use the root disk for Docker layers/cache.

To prepare the NVMe-backed builder, run:

  ${ROOT}/scripts/setup-docker-buildkit-nvme.sh

EOF
  docker_build_cmd=(docker build)
fi

if [ "${ALLOW_DOCKER_ROOT_BUILD:-0}" != "1" ]; then
  cat >&2 <<EOF
Refusing to start the full vLLM Docker build without ALLOW_DOCKER_ROOT_BUILD=1.

Why:
  - Docker data-root is currently /var/lib/docker on the root disk.
  - The full recipe builds a source PyTorch/ROCm base and can be very large.
  - The live DeepSeek stack on 8094 should not be disrupted by moving Docker.

Current safer options:
  - Keep using DeepSeek llama.cpp on 8094.
  - Move Docker data-root to /opt/deepseek-v41/archive during a planned downtime window, then run:

      ALLOW_DOCKER_ROOT_BUILD=1 ${ROOT}/scripts/build-vllm-rdna2-full-docker.sh

EOF
  exit 2
fi

mkdir -p "${SRC_ROOT}"

if [ ! -d "${VLLM_DIR}/.git" ]; then
  git clone "${VLLM_REPO}" "${VLLM_DIR}"
fi
if [ ! -d "${RECIPE_DIR}/.git" ]; then
  git clone "${RECIPE_REPO}" "${RECIPE_DIR}"
fi

git -C "${VLLM_DIR}" fetch --tags origin "${VLLM_REF}" || git -C "${VLLM_DIR}" fetch --tags origin
git -C "${VLLM_DIR}" checkout "${VLLM_REF}" || git -C "${VLLM_DIR}" checkout FETCH_HEAD
git -C "${RECIPE_DIR}" fetch --tags origin "${RECIPE_REF}" || git -C "${RECIPE_DIR}" fetch --tags origin
git -C "${RECIPE_DIR}" checkout "${RECIPE_REF}" || git -C "${RECIPE_DIR}" checkout FETCH_HEAD

if [ -n "$(git -C "${VLLM_DIR}" status --porcelain)" ] && [ "${ALLOW_DIRTY_VLLM:-0}" != "1" ]; then
  echo "Refusing to patch dirty vLLM checkout: ${VLLM_DIR}" >&2
  echo "Move it aside or set ALLOW_DIRTY_VLLM=1 for an already-patched build lane." >&2
  exit 2
fi

apply_patch_if_needed() {
  local patch_file="$1"
  if git -C "${VLLM_DIR}" apply --check "${patch_file}" >/dev/null 2>&1; then
    git -C "${VLLM_DIR}" apply "${patch_file}"
  elif git -C "${VLLM_DIR}" apply --reverse --check "${patch_file}" >/dev/null 2>&1; then
    echo "Patch already applied: ${patch_file}"
  else
    echo "Patch cannot be applied cleanly: ${patch_file}" >&2
    exit 2
  fi
}

for patch in \
  0001-gfx10x-platform-support.patch \
  0002-lds-tile-headdim256.patch \
  0003-softmax-segments.patch \
  0004-w4-blocking-256.patch \
  0005-base-image-gfx1030-arch.patch; do
  apply_patch_if_needed "${RECIPE_DIR}/patches/${patch}"
done

export DOCKER_BUILDKIT=1
export GPU_TARGETS=gfx1030
export PYTORCH_ROCM_ARCH=gfx1030
export TORCH_ROCM_ARCH=gfx1030

"${docker_build_cmd[@]}" \
  --build-arg "PYTORCH_ROCM_ARCH=gfx1030" \
  --build-arg "ARG_PYTORCH_ROCM_ARCH=gfx1030" \
  --build-arg "GPU_TARGETS=gfx1030" \
  -f "${VLLM_DIR}/docker/Dockerfile.rocm_base" \
  -t "${BASE_TAG}" \
  "${VLLM_DIR}"

"${docker_build_cmd[@]}" \
  --build-arg "BASE_IMAGE=${BASE_TAG}" \
  --build-arg "GPU_TARGETS=gfx1030" \
  --build-arg "PYTORCH_ROCM_ARCH=gfx1030" \
  --build-arg "ARG_PYTORCH_ROCM_ARCH=gfx1030" \
  --build-arg "BUILD_FA=0" \
  --build-arg "BUILD_TRITON=1" \
  -f "${VLLM_DIR}/docker/Dockerfile.rocm" \
  -t "${IMAGE_TAG}" \
  "${VLLM_DIR}"

docker run --rm --entrypoint bash "${IMAGE_TAG}" -lc '
python3 - <<PY
import importlib
for name in ("torch", "triton", "vllm"):
    mod = importlib.import_module(name)
    print(name, getattr(mod, "__version__", "ok"))
PY
'
