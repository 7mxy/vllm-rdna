#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_ROOT="${FRAMEWORK_SRC_ROOT:-/opt/deepseek-v41/archive/framework-src}"
AITER_REPO="${AITER_REPO:-https://github.com/ROCm/aiter.git}"
AITER_REF="${AITER_REF:-main}"
AITER_DIR="${AITER_DIR:-${SRC_ROOT}/aiter-gfx1030}"
ATOM_IMAGE="${ATOM_IMAGE:-rocm/atom:latest}"
IMAGE_TAG="${IMAGE_TAG:-local/aiter:gfx1030-source}"
APPLY_GFX1030_PATCHES="${APPLY_GFX1030_PATCHES:-1}"
RUN_INSTALL="${RUN_INSTALL:-1}"

mkdir -p "${SRC_ROOT}"

if [ ! -d "${AITER_DIR}/.git" ]; then
  git clone "${AITER_REPO}" "${AITER_DIR}"
fi

if [ -n "$(git -C "${AITER_DIR}" status --porcelain)" ]; then
  echo "Refusing to use dirty AITER checkout: ${AITER_DIR}" >&2
  echo "Set AITER_DIR to a clean/fresh path if you want another source build." >&2
  exit 2
fi

git -C "${AITER_DIR}" fetch --tags origin "${AITER_REF}" || git -C "${AITER_DIR}" fetch --tags origin
git -C "${AITER_DIR}" checkout "${AITER_REF}" || git -C "${AITER_DIR}" checkout FETCH_HEAD

if [ "${APPLY_GFX1030_PATCHES}" = "1" ]; then
  git -C "${AITER_DIR}" apply --3way "${ROOT}/patch-bank/candidates/0033-aiter-gfx1030-arch-gate-probe.patch"
  git -C "${AITER_DIR}" apply --3way "${ROOT}/patch-bank/candidates/0034-aiter-gfx1030-triton-mha-config.patch"
fi

cat <<EOF
AITER gfx1030 source tree prepared
repo:  ${AITER_REPO}
ref:   $(git -C "${AITER_DIR}" rev-parse HEAD)
dir:   ${AITER_DIR}

Policy:
  - real gfx1030 architecture
  - ENABLE_CK=0 by default
  - source-build only; no model load
EOF

if [ "${RUN_INSTALL}" != "1" ]; then
  exit 0
fi

docker build \
  --build-arg "ATOM_IMAGE=${ATOM_IMAGE}" \
  --build-arg "AITER_REF=$(git -C "${AITER_DIR}" rev-parse HEAD)" \
  -t "${IMAGE_TAG}" \
  -f - "${AITER_DIR}" <<'DOCKERFILE'
ARG ATOM_IMAGE=rocm/atom:latest
FROM ${ATOM_IMAGE}

ENV HSA_OVERRIDE_GFX_VERSION=10.3.0 \
    GPU_ARCHS=gfx1030 \
    PYTORCH_ROCM_ARCH=gfx1030 \
    TORCH_ROCM_ARCH=gfx1030 \
    CU_NUM=72 \
    ENABLE_CK=0 \
    AITER_LOG_LEVEL=WARNING

WORKDIR /src/aiter
COPY . /src/aiter
RUN python3 -m pip install --upgrade pip setuptools wheel ninja cmake \
    && python3 -m pip install -e . --no-build-isolation

ENTRYPOINT ["python3"]
DOCKERFILE

docker run --rm --entrypoint bash "${IMAGE_TAG}" -lc '
set -e
echo "AITER image built. No model load performed."
python3 - <<PY
import importlib
for name in ("torch", "aiter"):
    mod = importlib.import_module(name)
    print(name, getattr(mod, "__version__", "ok"))
PY
'

cat <<EOF

Next tiny-op probe:
  AITER_GFX1030_ALLOWLIST_PATCH=1 AITER_GFX1030_MHA_CONFIG_FROM=gfx1250 AITER_ENABLE_CK=0 AITER_RUN_TINY_OP=1 \\
    "${ROOT}/scripts/smoke-atom-aiter-gfx1030.sh"

First model-scale framework test must wait for an explicit GPU window.
EOF
