#!/usr/bin/env bash
set -euo pipefail

WORK_DIR="${WORK_DIR:-/opt/deepseek-v41/archive/vllm-rdna2-work}"
IMAGE="${IMAGE:-rocm/atom:latest}"
VLLM_REPO="${VLLM_REPO:-https://github.com/vllm-project/vllm.git}"
VLLM_REF="${VLLM_REF:-v0.27.1}"
RECIPE_REPO="${RECIPE_REPO:-https://github.com/leapdragon/vllm-rdna2-recipe.git}"
RECIPE_REF="${RECIPE_REF:-main}"

mkdir -p "${WORK_DIR}"

cat <<EOF
Building vLLM RDNA2 into an NVMe-mounted prefix
image:      ${IMAGE}
work dir:   ${WORK_DIR}
vLLM ref:   ${VLLM_REF}
recipe:     ${RECIPE_REPO} @ ${RECIPE_REF}

This does not touch the live DeepSeek service on host port 8094.
It does not bake a large Docker image; heavy artifacts live on NVMe.
It reuses Atom's /opt/venv ROCm Torch/Triton and refuses generic torch/CUDA
dependency upgrades.
EOF

docker run --rm --network=host \
  -v "${WORK_DIR}:/work" \
  -e VLLM_REPO="${VLLM_REPO}" \
  -e VLLM_REF="${VLLM_REF}" \
  -e RECIPE_REPO="${RECIPE_REPO}" \
  -e RECIPE_REF="${RECIPE_REF}" \
  -e VLLM_TARGET_DEVICE=rocm \
  -e GPU_TARGETS=gfx1030 \
  -e PYTORCH_ROCM_ARCH=gfx1030 \
  -e TORCH_ROCM_ARCH=gfx1030 \
  -e AMDGPU_TARGETS=gfx1030 \
  -e SETUPTOOLS_SCM_PRETEND_VERSION=0.27.1 \
  -e MAX_JOBS="${MAX_JOBS:-16}" \
  -e PIP_CACHE_DIR=/work/cache/pip \
  -e TORCH_EXTENSIONS_DIR=/work/cache/torch_extensions \
  --entrypoint bash \
  "${IMAGE}" -lc '
set -euo pipefail

PY=/opt/venv/bin/python
PIP="/opt/venv/bin/python -m pip"
PREFIX=/work/prefix
SITE="${PREFIX}/lib/python3.12/site-packages"

mkdir -p /work/src /work/cache/pip /work/cache/torch_extensions /work/cache/compile "${SITE}"

${PY} - <<PY
import importlib.metadata as m
from packaging.version import Version
for pkg in ("torch", "triton"):
    print(pkg, m.version(pkg))
torch_version = m.version("torch").split("+", 1)[0]
if Version(torch_version) < Version("2.13.0") and "${ALLOW_OLD_TORCH_BUILD:-0}" != "1":
    raise SystemExit(
        "Atom Torch is too old for vLLM 0.27.1 ROCm stable-libtorch "
        f"extensions ({torch_version} < 2.13.0). Set ALLOW_OLD_TORCH_BUILD=1 "
        "only to reproduce the known compile failure; use the full Docker "
        "base build for a real vLLM image."
    )
PY

if [ ! -d /work/src/vllm-rdna2/.git ]; then
  git clone "${VLLM_REPO}" /work/src/vllm-rdna2
fi

if [ ! -d /work/src/vllm-rdna2-recipe/.git ]; then
  git clone "${RECIPE_REPO}" /work/src/vllm-rdna2-recipe
fi

git -C /work/src/vllm-rdna2-recipe fetch --tags origin "${RECIPE_REF}" || git -C /work/src/vllm-rdna2-recipe fetch --tags origin
git -C /work/src/vllm-rdna2-recipe checkout "${RECIPE_REF}" || git -C /work/src/vllm-rdna2-recipe checkout FETCH_HEAD

if [ ! -f /work/src/vllm-rdna2/.rdna2_patches_applied ]; then
  if [ -n "$(git -C /work/src/vllm-rdna2 status --porcelain)" ]; then
    echo "Refusing to patch dirty vLLM checkout: /work/src/vllm-rdna2" >&2
    echo "Move it aside or set WORK_DIR to a fresh directory." >&2
    exit 2
  fi
  git -C /work/src/vllm-rdna2 fetch --tags origin "${VLLM_REF}" || git -C /work/src/vllm-rdna2 fetch --tags origin
  git -C /work/src/vllm-rdna2 checkout "${VLLM_REF}" || git -C /work/src/vllm-rdna2 checkout FETCH_HEAD
  cd /work/src/vllm-rdna2
  git apply /work/src/vllm-rdna2-recipe/patches/0001-gfx10x-platform-support.patch
  git apply /work/src/vllm-rdna2-recipe/patches/0002-lds-tile-headdim256.patch
  git apply /work/src/vllm-rdna2-recipe/patches/0003-softmax-segments.patch
  git apply /work/src/vllm-rdna2-recipe/patches/0004-w4-blocking-256.patch
  {
    echo "vLLM=${VLLM_REF}"
    echo "recipe=${RECIPE_REF}"
    git -C /work/src/vllm-rdna2 rev-parse HEAD
  } > /work/src/vllm-rdna2/.rdna2_patches_applied
fi

cd /work/src/vllm-rdna2
# Install top-level requirements only. Transitive dependency resolution tries to
# pull generic torch/CUDA wheels; Atom already carries the ROCm Torch/Triton
# stack we need.
${PIP} install --prefix "${PREFIX}" --ignore-installed --no-deps -r requirements/rocm.txt
${PIP} install --prefix "${PREFIX}" --ignore-installed --no-deps \
  vcs-versioning \
  semantic_version
VLLM_TARGET_DEVICE=rocm \
GPU_TARGETS=gfx1030 \
PYTORCH_ROCM_ARCH=gfx1030 \
TORCH_ROCM_ARCH=gfx1030 \
PYTHONPATH="${SITE}:${PYTHONPATH:-}" \
${PIP} install --prefix "${PREFIX}" --ignore-installed --no-build-isolation --no-deps -e .

${PIP} install --prefix "${PREFIX}" --ignore-installed --no-deps \
  /work/src/vllm-rdna2-recipe/plugins/fd_rdna2 \
  /work/src/vllm-rdna2-recipe/plugins/ar_rdna2

PYTHONPATH="${SITE}:${PYTHONPATH:-}" ${PY} - <<PY
import importlib
for name in ("torch", "triton", "vllm", "fd_rdna2", "ar_rdna2"):
    mod = importlib.import_module(name)
    print(name, getattr(mod, "__version__", "ok"))
PY
'

cat <<EOF

NVMe vLLM prefix is ready:
  ${WORK_DIR}/prefix

Run with:
  PYTHONPATH=${WORK_DIR}/prefix/lib/python3.12/site-packages:/opt/venv/lib/python3.12/site-packages
  ${WORK_DIR}/prefix/bin/vllm

Portainer stack:
  deploy/portainer-qwen-vllm-v620-rdna2-nvme-tp2.yml
EOF
