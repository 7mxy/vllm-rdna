#!/usr/bin/env bash
# Post-boot verification for the one-shot 7.0.0-42 HWE kernel probe (P2P eviction-storm fix).
# No sudo needed. Does NOT start C2: the unit hard-refuses any kernel except 6.8.0-147-generic
# (ExecStartPre: test "$(uname -r)" = 6.8.0-147-generic), so prod stays down until we boot back.
set -uo pipefail

echo "=== kernel (expect 7.0.0-42-generic) ==="
uname -r

echo "=== cmdline (amdgpu params must carry over) ==="
cat /proc/cmdline

echo "=== amdgpu module ==="
lsmod | grep -E '^amdgpu' || echo "amdgpu NOT loaded  <-- FAIL"

echo "=== kfd / render nodes ==="
ls -la /dev/kfd /dev/dri/renderD* 2>&1

echo "=== GPUs ==="
rocm-smi --showproductname 2>&1 | grep -E 'GPU\[|Card Series|Card Model' || echo "rocm-smi failed  <-- FAIL"

echo "=== amdgpu/kfd messages this boot ==="
journalctl -k -b --no-pager 2>/dev/null \
  | grep -iE 'amdgpu|amdkfd|kfd|gfxhub|page fault|reset|evict' | tail -40

echo "=== kfd topology gpu ids ==="
for n in /sys/class/kfd/kfd/topology/nodes/*; do
  printf 'node %s gpu_id ' "$(basename "$n")"; cat "$n/gpu_id" 2>/dev/null
done

echo "=== torch / device view in the campaign venv ==="
/opt/deepseek-v41/venv/bin/python - <<'PY'
import torch
print("torch", torch.__version__, "cuda_available", torch.cuda.is_available(), "count", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i))
PY

echo "=== C2 must be inactive (kernel guard) ==="
systemctl --user is-active dsv4-c2.service 2>&1 || true

echo "=== verdict ==="
k=$(uname -r)
if [ "$k" = "7.0.0-42-generic" ] && lsmod | grep -q '^amdgpu' && [ -e /dev/kfd ] \
   && /opt/deepseek-v41/venv/bin/python -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() and torch.cuda.device_count()==4 else 1)' 2>/dev/null; then
  echo "BOOT7_OK: kernel, amdgpu, kfd and 4 GPUs visible -> run boot7_repro.sh"
else
  echo "BOOT7_FAIL: do not run P2P tests; power-cycle back to the 6.8 default (GRUB_DEFAULT stays 6.8.0-147)."
fi
