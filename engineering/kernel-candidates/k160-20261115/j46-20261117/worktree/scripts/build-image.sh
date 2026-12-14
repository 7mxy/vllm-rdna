#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE_TAG="${IMAGE_TAG:-local/llama.cpp-dsv4-v620-rocm:gfx1030-20260809}"
ROCM_BASE_IMAGE="${ROCM_BASE_IMAGE:-ghcr.io/ggml-org/llama.cpp:server-rocm-b10257}"
LLAMA_FORK="${LLAMA_FORK:-https://github.com/ggml-org/llama.cpp.git}"
LLAMA_REF="${LLAMA_REF:-gg/dsv4-fix-dflash-load}"
GGML_SCHED_MAX_SPLIT_INPUTS="${GGML_SCHED_MAX_SPLIT_INPUTS:-128}"
HIP_EXTRA_FLAGS="${HIP_EXTRA_FLAGS:-}"
GGML_HIP_RCCL="${GGML_HIP_RCCL:-OFF}"
GGML_HIP_NO_VMM="${GGML_HIP_NO_VMM:-OFF}"
PATCH_SERIES="${PATCH_SERIES:-}"
PATCH_CACHE_BUST=""

if [ -n "${PATCH_SERIES}" ]; then
  PATCH_CACHE_INPUT="$(mktemp)"
  trap 'rm -f "${PATCH_CACHE_INPUT}"' EXIT
  for patch in ${PATCH_SERIES}; do
    sha256sum "${ROOT}/patch-bank/selected/${patch}" >> "${PATCH_CACHE_INPUT}"
  done
  PATCH_CACHE_BUST="$(sha256sum "${PATCH_CACHE_INPUT}" | awk '{print $1}')"
fi

docker build \
  --build-arg "ROCM_BASE_IMAGE=${ROCM_BASE_IMAGE}" \
  --build-arg "LLAMA_FORK=${LLAMA_FORK}" \
  --build-arg "LLAMA_REF=${LLAMA_REF}" \
  --build-arg "GGML_SCHED_MAX_SPLIT_INPUTS=${GGML_SCHED_MAX_SPLIT_INPUTS}" \
  --build-arg "HIP_EXTRA_FLAGS=${HIP_EXTRA_FLAGS}" \
  --build-arg "GGML_HIP_RCCL=${GGML_HIP_RCCL}" \
  --build-arg "GGML_HIP_NO_VMM=${GGML_HIP_NO_VMM}" \
  --build-arg "PATCH_SERIES=${PATCH_SERIES}" \
  --build-arg "PATCH_CACHE_BUST=${PATCH_CACHE_BUST}" \
  -t "${IMAGE_TAG}" \
  -f "${ROOT}/docker/Dockerfile.rocm-gfx1030" \
  "${ROOT}"

docker run --rm --entrypoint /bin/bash "${IMAGE_TAG}" -lc \
  'cat /opt/llama.cpp-remote.txt; cat /opt/llama.cpp-ref.txt; cat /opt/llama.cpp-commit.txt; cat /opt/llama.cpp-patch-series.txt; /opt/llama.cpp/build/bin/llama-cli --version'
