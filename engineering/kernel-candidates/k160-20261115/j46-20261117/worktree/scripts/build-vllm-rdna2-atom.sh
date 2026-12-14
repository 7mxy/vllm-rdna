#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

IMAGE_TAG="${IMAGE_TAG:-local/vllm-rdna2:gfx1030-qwen-deepseek-20260821}"
VLLM_REF="${VLLM_REF:-v0.27.1}"
VLLM_REPO="${VLLM_REPO:-https://github.com/vllm-project/vllm.git}"
RECIPE_REPO="${RECIPE_REPO:-https://github.com/leapdragon/vllm-rdna2-recipe.git}"
RECIPE_REF="${RECIPE_REF:-main}"

cat <<EOF
Building V620/gfx1030 vLLM RDNA2 image
image:       ${IMAGE_TAG}
vLLM ref:    ${VLLM_REF}
recipe ref:  ${RECIPE_REF}

Policy:
  - DeepSeek llama.cpp on host port 8094 is not touched.
  - This build does not load a model or allocate GPU VRAM.
  - AITER stays disabled by default.
  - Qwen HF/AWQ local models are the first runnable target.
  - DeepSeek vLLM code is included, but local DeepSeek weights are GGUF-only.
EOF

export DOCKER_BUILDKIT=1
export GPU_TARGETS=gfx1030
export PYTORCH_ROCM_ARCH=gfx1030
export TORCH_ROCM_ARCH=gfx1030

docker build \
  --build-arg "VLLM_REF=${VLLM_REF}" \
  --build-arg "VLLM_REPO=${VLLM_REPO}" \
  --build-arg "RECIPE_REPO=${RECIPE_REPO}" \
  --build-arg "RECIPE_REF=${RECIPE_REF}" \
  -f "${ROOT}/docker/Dockerfile.vllm-rdna2-atom" \
  -t "${IMAGE_TAG}" \
  "${ROOT}"

docker run --rm --entrypoint bash "${IMAGE_TAG}" -lc '
set -e
python3 - <<PY
import importlib
for name in ("torch", "triton", "vllm", "fd_rdna2", "ar_rdna2"):
    mod = importlib.import_module(name)
    print(name, getattr(mod, "__version__", "ok"))
PY
'

cat <<EOF

Built: ${IMAGE_TAG}

First Qwen serve target:
  deploy/portainer-qwen-vllm-v620-rdna2-tp2.yml

DeepSeek vLLM note:
  Build support is present in vLLM, but this host currently has DeepSeek GGUF
  weights for llama.cpp, not HF/safetensors weights for vLLM.
EOF
