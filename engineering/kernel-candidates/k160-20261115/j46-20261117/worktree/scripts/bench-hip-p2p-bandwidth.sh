#!/usr/bin/env bash
set -euo pipefail

IMAGE_TAG="${IMAGE_TAG:-local/llama.cpp-dsv4-v620-rocm:gfx1030-bughunt-radix-dspark-128k-latest}"
COPY_MIB="${COPY_MIB:-256}"
REPEAT="${REPEAT:-16}"
OUT_DIR="${OUT_DIR:-results/hip-p2p-bandwidth-$(date -u +%Y%m%dT%H%M%SZ)}"

mkdir -p "${OUT_DIR}"

docker run --rm \
  --device /dev/kfd:/dev/kfd \
  --device /dev/dri:/dev/dri \
  --group-add video \
  --ipc=host \
  --security-opt seccomp=unconfined \
  --entrypoint /bin/bash \
  -e HSA_OVERRIDE_GFX_VERSION=10.3.0 \
  -v "${PWD}:/work" \
  -w /work \
  "${IMAGE_TAG}" \
  -lc "hipcc --offload-arch=gfx1030 -O3 scripts/hip-p2p-bandwidth.cpp -o /tmp/hip-p2p-bandwidth && /tmp/hip-p2p-bandwidth '${COPY_MIB}' '${REPEAT}'" \
  | tee "${OUT_DIR}/hip-p2p-bandwidth.md"

echo "saved=${OUT_DIR}/hip-p2p-bandwidth.md"
