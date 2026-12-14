#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${ROOT}/patch-bank/generated"
mkdir -p "${OUT}"
find "${OUT}" -maxdepth 1 -type f \( -name '*.patch' -o -name 'commits.txt' \) -delete

WORK="${WORK:-/tmp/deepseek-v4-v620-patch-bank}"
mkdir -p "${WORK}"

append_commit_patch() {
  local repo="$1" out="$2"
  shift 2
  local commit
  for commit in "$@"; do
    git -C "${repo}" format-patch --stdout "${commit}^..${commit}" >> "${out}" || true
  done
}

clone_ref() {
  local name="$1" url="$2" ref="$3"
  local dir="${WORK}/${name}"
  if [[ ! -d "${dir}/.git" ]]; then
    git clone --filter=blob:none "${url}" "${dir}"
  fi
  git -C "${dir}" fetch --depth 64 origin "${ref}"
  git -C "${dir}" checkout --detach FETCH_HEAD
  git -C "${dir}" rev-parse HEAD
}

CARLOS_COMMIT="$(clone_ref carlos-1bit-turbo https://github.com/carlosfundora/llama.cpp-1-bit-turbo.git integration)"
NISPARKS_COMMIT="$(clone_ref nisparks-dsv4 https://github.com/nisparks/llama.cpp.git wip/deepseek-v4-support)"
ANTIREZ_COMMIT="$(clone_ref antirez-dsv4 https://github.com/antirez/llama.cpp-deepseek-v4-flash.git main)"

git -C "${WORK}/carlos-1bit-turbo" format-patch --stdout a2cde887^..607d78f3 -- \
  ggml/include/ggml.h \
  ggml/src/ggml-common.h \
  ggml/src/ggml-cuda \
  ggml/src/ggml-quants.c \
  ggml/src/ggml-quants.h \
  ggml/src/ggml.c \
  > "${OUT}/carlos-rdna2-quant-kernels.patch" || true

git -C "${WORK}/nisparks-dsv4" format-patch --stdout 14660a64^..9d364087 -- \
  ggml/include/ggml.h \
  ggml/src/ggml-cuda \
  ggml/src/ggml.c \
  src/llama-memory-deepseek4.cpp \
  src/models/deepseek4.cpp \
  > "${OUT}/nisparks-dsv4-speed-lane.patch" || true

git -C "${WORK}/antirez-dsv4" format-patch --stdout HEAD~8..HEAD -- \
  src/models/deepseek4.cpp \
  src/llama-memory*.cpp \
  ggml/src/ggml-cuda/dsv4*.cu \
  > "${OUT}/antirez-dsv4-historical-recent.patch" || true

if [[ -d /opt/deepseek-v41/historical-projects/qwen36-mtp-bench/domvox-turboquant-hip/.git ]]; then
  append_commit_patch /opt/deepseek-v41/historical-projects/qwen36-mtp-bench/domvox-turboquant-hip \
    "${OUT}/local-domvox-v620-hip-speed.patch" \
    4f5be14e0 \
    4b95731e0 \
    c6a402d3d \
    ae9814cd5 \
    4b92c8d42 \
    a13c3db12 \
    c8fe7780c
fi

if [[ -d /opt/deepseek-v41/historical-projects/qwen36-mtp-bench/fairydreaming-dsv4/.git ]]; then
  append_commit_patch /opt/deepseek-v41/historical-projects/qwen36-mtp-bench/fairydreaming-dsv4 \
    "${OUT}/local-fairydreaming-dsv4-hip-speed.patch" \
    d06ddd358 \
    ccb0c3422 \
    bc81d47ab \
    3e037f313 \
    78d2f5246 \
    e3e3d1263 \
    d5a3ae641 \
    00f5442cc \
    024c46ae4
fi

cat > "${OUT}/commits.txt" <<EOF
carlos-1bit-turbo integration ${CARLOS_COMMIT}
nisparks-dsv4 wip/deepseek-v4-support ${NISPARKS_COMMIT}
antirez-dsv4 main ${ANTIREZ_COMMIT}
local-domvox /opt/deepseek-v41/historical-projects/qwen36-mtp-bench/domvox-turboquant-hip $(git -C /opt/deepseek-v41/historical-projects/qwen36-mtp-bench/domvox-turboquant-hip rev-parse HEAD 2>/dev/null || true)
local-fairydreaming /opt/deepseek-v41/historical-projects/qwen36-mtp-bench/fairydreaming-dsv4 $(git -C /opt/deepseek-v41/historical-projects/qwen36-mtp-bench/fairydreaming-dsv4 rev-parse HEAD 2>/dev/null || true)
EOF

echo "wrote ${OUT}"
