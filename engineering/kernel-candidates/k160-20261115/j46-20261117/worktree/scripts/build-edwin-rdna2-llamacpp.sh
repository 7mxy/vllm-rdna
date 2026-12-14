#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export IMAGE_TAG="${IMAGE_TAG:-local/llama.cpp-dsv4-v620-rocm:gfx1030-edwin-rdna2-$(date -u +%Y%m%d)}"
export ROCM_BASE_IMAGE="${ROCM_BASE_IMAGE:-ghcr.io/ggml-org/llama.cpp:server-rocm}"
export LLAMA_FORK="${LLAMA_FORK:-https://github.com/edwinbrowwn/llama.cpp-rdna2.git}"
export LLAMA_REF="${LLAMA_REF:-master}"
export GGML_HIP_RCCL="${GGML_HIP_RCCL:-ON}"
export GGML_HIP_NO_VMM="${GGML_HIP_NO_VMM:-ON}"
export GGML_SCHED_MAX_SPLIT_INPUTS="${GGML_SCHED_MAX_SPLIT_INPUTS:-128}"

exec "${ROOT}/scripts/build-image.sh"
