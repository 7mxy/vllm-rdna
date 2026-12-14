#!/usr/bin/env bash
# Guarded window: stop prod C2, run the 4-GPU kp_v41_gather micro test (small tensors), ALWAYS restore prod.
set -u
D=/opt/deepseek-v41/kernels/kp_v41
OUT=$D/ar-microtest-out; mkdir -p $OUT; WLOG=$OUT/window.log
LOCK=/tmp/dsv4-v620-performance.lock
log(){ echo "$(date -u +%FT%TZ) $*" | tee -a "$WLOG"; }
restore() {
  log "[restore] begin"
  for p in $(pgrep -f 'gpu_ar_microtest.py' 2>/dev/null); do kill -9 "$p" 2>/dev/null; done
  for i in $(seq 1 24); do n=$(ls -A /sys/class/kfd/kfd/proc 2>/dev/null | wc -l); [ "$n" = 0 ] && break; sleep 5; done
  rm -f /dev/shm/kp-a2a-v41ar-* 2>/dev/null
  local deadline=$((SECONDS+900))
  while :; do
    curl -s -m3 -o /dev/null -w '%{http_code}' http://127.0.0.1:18320/health 2>/dev/null | grep -q 200 && { log "[restore] prod C2 healthy"; return 0; }
    systemctl --user is-active -q dsv4-c2 || systemctl --user is-activating -q dsv4-c2 2>/dev/null || { systemctl --user reset-failed dsv4-c2 2>/dev/null; systemctl --user start --no-block dsv4-c2; }
    sleep 15
    [ "$SECONDS" -ge "$deadline" ] && { log "[restore] PROD STILL DOWN after 900s - ALERT"; return 2; }
  done
}
trap restore EXIT
log "[win] stopping prod C2"; systemctl --user stop dsv4-c2; sleep 8
for i in $(seq 1 24); do n=$(ls -A /sys/class/kfd/kfd/proc 2>/dev/null | wc -l); [ "$n" = 0 ] && break; sleep 5; done
flock --nonblock $LOCK true || { log "[win] lock still held - ABORT"; exit 3; }
log "[win] running micro test"
flock --nonblock $LOCK timeout 300 env -i HOME=/opt/deepseek-v41/host PATH=/usr/bin:/bin HIP_VISIBLE_DEVICES=0,1,2,3 HSA_FORCE_FINE_GRAIN_PCIE=1 NCCL_P2P_DISABLE=1 \
  LD_LIBRARY_PATH=/opt/deepseek-v41/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib:/opt/deepseek-v41/venv/lib/python3.12/site-packages/_rocm_sdk_libraries/lib:/opt/deepseek-v41/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib:/opt/deepseek-v41/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib/host-math/lib:/opt/deepseek-v41/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib/rocm_sysdeps/lib:/opt/deepseek-v41/venv/lib/python3.12/site-packages/torch/lib KP_A2A_KEY=v41ar-$$ OUT=$OUT \
  /opt/deepseek-v41/venv/bin/torchrun --nproc_per_node 4 --master_port 29571 $D/gpu_ar_microtest.py 2>&1 | tail -40 | tee -a "$WLOG"
log "[win] rc=${PIPESTATUS[0]}"
