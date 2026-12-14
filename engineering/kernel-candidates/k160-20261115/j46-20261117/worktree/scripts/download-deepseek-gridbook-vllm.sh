#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-local/vllm-rdna2:gfx1030-gridbook-20260822}"
REPO_ID="${REPO_ID:-rdtand/DeepSeek-V4-Flash-0731-PrismaQuant-AQUA-gridbook-87GB-spark-vllm}"
DEST="${DEST:-/opt/deepseek-v41/archive/vllm-models/DeepSeek-V4-Flash-0731-gridbook-87GB}"
HF_HOME_DIR="${HF_HOME_DIR:-/opt/deepseek-v41/archive/hf-cache}"

mkdir -p "${DEST}" "${HF_HOME_DIR}"

docker run --rm --network=host \
  -e HF_HOME=/hf-cache \
  -e HUGGINGFACE_HUB_CACHE=/hf-cache/hub \
  -v "${DEST}:/model" \
  -v "${HF_HOME_DIR}:/hf-cache" \
  --entrypoint bash \
  "${IMAGE}" -lc "
set -euo pipefail
hf download '${REPO_ID}' \
  --local-dir /model
python3 - <<'PY'
from pathlib import Path
root = Path('/model')
for name in ('config.json', 'generation_config.json', 'model.safetensors', 'quant_config.json'):
    p = root / name
    print(name, p.exists(), p.stat().st_size if p.exists() else 0)
PY
"
