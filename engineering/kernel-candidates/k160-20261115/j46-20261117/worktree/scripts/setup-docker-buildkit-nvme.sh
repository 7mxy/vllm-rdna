#!/usr/bin/env bash
set -euo pipefail

BUILDER_NAME="${BUILDER_NAME:-vllm-nvme}"
STATE_ROOT="${STATE_ROOT:-/opt/deepseek-v41/archive/docker-buildkit-state}"
STATE_DIR="${STATE_ROOT}/${BUILDER_NAME}0"
VOLUME_NAME="buildx_buildkit_${BUILDER_NAME}0_state"

mkdir -p "${STATE_DIR}"

if ! docker volume inspect "${VOLUME_NAME}" >/dev/null 2>&1; then
  docker volume create \
    --driver local \
    --opt type=none \
    --opt o=bind \
    --opt device="${STATE_DIR}" \
    "${VOLUME_NAME}" >/dev/null
fi

if ! docker buildx inspect "${BUILDER_NAME}" >/dev/null 2>&1; then
  docker buildx create \
    --name "${BUILDER_NAME}" \
    --driver docker-container \
    --use \
    --bootstrap >/dev/null
else
  docker buildx use "${BUILDER_NAME}"
  docker buildx inspect "${BUILDER_NAME}" --bootstrap >/dev/null
fi

docker volume inspect "${VOLUME_NAME}" --format \
  "BuildKit volume {{.Name}} -> {{index .Options \"device\"}}"
docker buildx inspect "${BUILDER_NAME}"
