#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE_TAG="${IMAGE_TAG:-local/llama.cpp-dsv4-v620-vulkan:pr26585-20260811}"
LLAMA_FORK="${LLAMA_FORK:-https://github.com/kh0pper/llama.cpp.git}"
LLAMA_REF="${LLAMA_REF:-vulkan-cont-transpose-02}"
GGML_SCHED_MAX_SPLIT_INPUTS="${GGML_SCHED_MAX_SPLIT_INPUTS:-128}"

docker build \
  --build-arg "LLAMA_FORK=${LLAMA_FORK}" \
  --build-arg "LLAMA_REF=${LLAMA_REF}" \
  --build-arg "GGML_SCHED_MAX_SPLIT_INPUTS=${GGML_SCHED_MAX_SPLIT_INPUTS}" \
  -t "${IMAGE_TAG}" \
  -f "${ROOT}/docker/Dockerfile.vulkan" \
  "${ROOT}"

docker run --rm --entrypoint /bin/bash "${IMAGE_TAG}" -lc \
  'cat /opt/llama.cpp-remote.txt; cat /opt/llama.cpp-ref.txt; cat /opt/llama.cpp-commit.txt; /opt/llama.cpp/build/bin/llama-cli --version'
