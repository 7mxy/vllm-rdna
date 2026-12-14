#!/usr/bin/env bash
# Guarded kp_a2a bench: stop C2, run the 4-rank bench on the free GPUs, ALWAYS restore C2.
set -uo pipefail
VENV=/opt/deepseek-v41/venv; SDK=$VENV/lib/python3.12/site-packages/_rocm_sdk_devel
export HIP_PATH=$SDK ROCM_PATH=$SDK ROCM_HOME=$SDK
export LD_LIBRARY_PATH=$VENV/lib/python3.12/site-packages/_rocm_sdk_core/lib:$VENV/lib/python3.12/site-packages/_rocm_sdk_libraries/lib:$SDK/lib:$SDK/lib/host-math/lib:$SDK/lib/rocm_sysdeps/lib:$VENV/lib/python3.12/site-packages/torch/lib
OUT=/opt/deepseek-v41/kernels/kp_a2a/bench-out; rm -rf "$OUT/a2a"; mkdir -p "$OUT"
restore(){ systemctl --user reset-failed dsv4-c2 2>/dev/null; systemctl --user start dsv4-c2
  for i in $(seq 1 180); do curl -s -m3 -o /dev/null -w '%{http_code}' http://127.0.0.1:18320/health 2>/dev/null|grep -q 200 && { echo "[a2a] C2 restored health 200"; return 0; }; sleep 2; done
  echo "[a2a] C2 RESTORE FAILED — ALERT"; }
trap restore EXIT
echo "[a2a] other GPU users check:"; pgrep -af 'cilla|maya|llama' 2>/dev/null|grep -vE 'ollama|pgrep' && { echo "[a2a] ABORT: other GPU user"; exit 3; } || echo "  none"
echo "[a2a] stopping C2"; systemctl --user stop dsv4-c2
for i in $(seq 1 90); do [ "$(ls /sys/class/kfd/kfd/proc 2>/dev/null|wc -l)" -eq 0 ] && break; sleep 2; done
echo "[a2a] KFD clients now: $(ls /sys/class/kfd/kfd/proc 2>/dev/null|wc -l)"
echo "[a2a] running bench"
ARM_OUT="$OUT" timeout 320 $VENV/bin/python -B /opt/deepseek-v41/kernels/kp_a2a/kp_a2a_bench.py
echo "[a2a] bench rc=$?"
