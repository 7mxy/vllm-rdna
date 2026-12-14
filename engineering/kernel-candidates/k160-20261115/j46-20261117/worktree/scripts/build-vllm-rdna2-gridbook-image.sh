#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE_IMAGE="${BASE_IMAGE:-local/vllm-rdna2:gfx1030-qwen-runtime-20260822-fixed}"
IMAGE_TAG="${IMAGE_TAG:-local/vllm-rdna2:gfx1030-gridbook-20260822}"
GRIDBOOK_VERSION="${GRIDBOOK_VERSION:-0.8.10}"
BUILDX_BUILDER="${BUILDX_BUILDER-vllm-nvme}"

docker_build_cmd=()
if [ "${BUILDX_BUILDER}" != "none" ] && [ -n "${BUILDX_BUILDER}" ] && docker buildx inspect "${BUILDX_BUILDER}" >/dev/null 2>&1; then
  docker_build_cmd=(docker buildx build --builder "${BUILDX_BUILDER}" --load)
else
  docker_build_cmd=(env DOCKER_BUILDKIT=0 docker build)
fi

"${docker_build_cmd[@]}" \
  --build-arg "BASE_IMAGE=${BASE_IMAGE}" \
  --build-arg "GRIDBOOK_VERSION=${GRIDBOOK_VERSION}" \
  -f "${ROOT}/docker/Dockerfile.vllm-rdna2-gridbook" \
  -t "${IMAGE_TAG}" \
  "${ROOT}"

docker run --rm --network=host --entrypoint bash "${IMAGE_TAG}" -lc '
python3 - <<PY
import gridbook
import gridbook.plugin as plugin
import vllm
from vllm.model_executor.layers.quantization import QUANTIZATION_METHODS
plugin.register()
print("vllm", vllm.__version__)
print("gridbook", getattr(gridbook, "__version__", "unknown"))
print("gridbook_registered", "gridbook" in QUANTIZATION_METHODS)
print("prismaquant_registered", "prismaquant" in QUANTIZATION_METHODS)
PY
'
