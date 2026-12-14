#!/usr/bin/env bash
set -euo pipefail

echo "== git =="
git status --short
git remote -v || true

echo
echo "== disk =="
df -h / /opt/deepseek-v41/archive 2>/dev/null || df -h /

echo
echo "== docker =="
docker ps --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}'

echo
echo "== rocm =="
if command -v rocm-smi >/dev/null 2>&1; then
  rocm-smi --showproductname --showmeminfo vram --showuse
else
  echo "rocm-smi not found"
fi

echo
echo "== models =="
find /opt/deepseek-v41/archive/benchmark-models -maxdepth 3 -type f -name '*.gguf' 2>/dev/null | sort | sed -n '1,80p' || true

