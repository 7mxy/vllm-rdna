#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/opt/deepseek-v41/historical-projects/deepseek-v4-v620-llamacpp}"
SRC_ROOT="${SRC_ROOT:-/opt/deepseek-v41/archive/vllm-rdna2-build-src}"
IMAGE_TAG="${IMAGE_TAG:-local/vllm-rdna2:gfx1030-blivion-dsv4-20260821}"
BASE_TAG="${BASE_TAG:-local/vllm-rdna2:gfx1030-blivion-rocm-base-20260821}"
BUILDX_BUILDER="${BUILDX_BUILDER:-vllm-nvme}"
LOG_DIR="${LOG_DIR:-/opt/deepseek-v41/archive/vllm-rdna2-build-src/logs}"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/vllm-blivion-rdna2-watch.log}"
SLEEP_SECONDS="${SLEEP_SECONDS:-60}"

mkdir -p "${LOG_DIR}"
exec > >(tee -a "${LOG_FILE}") 2>&1

cd "${PROJECT_ROOT}"

stamp() {
    date -u '+%Y-%m-%dT%H:%M:%SZ'
}

image_exists() {
    docker image inspect "${IMAGE_TAG}" >/dev/null 2>&1
}

build_is_running() {
    local self="$$"
    ps -eo pid=,cmd= | awk -v self="${self}" '
        $1 == self { next }
        index($0, "watch-vllm-blivion-rdna2-build.sh") { next }
        index($0, "ps -eo pid=,cmd=") { next }
        index($0, " awk ") || index($0, "/awk ") { next }
        index($0, "scripts/build-vllm-blivion-rdna2-docker.sh") { found = 1 }
        index($0, "docker buildx build") && index($0, "--builder vllm-nvme") { found = 1 }
        index($0, "docker-buildx buildx build") && index($0, "--builder vllm-nvme") { found = 1 }
        END { exit found ? 0 : 1 }
    '
}

echo "[$(stamp)] watchdog starting"
echo "[$(stamp)] project=${PROJECT_ROOT}"
echo "[$(stamp)] src_root=${SRC_ROOT}"
echo "[$(stamp)] image=${IMAGE_TAG}"
echo "[$(stamp)] base=${BASE_TAG}"
echo "[$(stamp)] builder=${BUILDX_BUILDER}"

while true; do
    if image_exists; then
        echo "[$(stamp)] final image exists; watchdog complete: ${IMAGE_TAG}"
        exit 0
    fi

    if build_is_running; then
        echo "[$(stamp)] build already running; waiting ${SLEEP_SECONDS}s"
        sleep "${SLEEP_SECONDS}"
        continue
    fi

    echo "[$(stamp)] no build process found; starting/resuming build"
    ALLOW_DOCKER_ROOT_BUILD=1 \
    BUILDKIT_PROGRESS=plain \
    BUILDX_BUILDER="${BUILDX_BUILDER}" \
    SRC_ROOT="${SRC_ROOT}" \
    IMAGE_TAG="${IMAGE_TAG}" \
    BASE_TAG="${BASE_TAG}" \
        scripts/build-vllm-blivion-rdna2-docker.sh

    echo "[$(stamp)] build command exited; checking final image"
    if image_exists; then
        echo "[$(stamp)] final image exists; watchdog complete: ${IMAGE_TAG}"
        exit 0
    fi

    echo "[$(stamp)] final image missing after build exit; retrying in ${SLEEP_SECONDS}s"
    sleep "${SLEEP_SECONDS}"
done
