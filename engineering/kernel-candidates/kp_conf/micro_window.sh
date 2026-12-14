#!/usr/bin/env bash
# Guarded single-GPU microbench window: stop prod (systemd dsv4-c2), run kp_decode_opbench3.py on GPU 0 under the lock,
# ALWAYS restore prod to health 200. Hard cap 15 min.
set -u
C=/opt/deepseek-v41/kernels/kp_conf
OUT=$C/out/micro-$(date -u +%Y%m%dT%H%M%SZ); mkdir -p "$OUT"
LOCK=/tmp/dsv4-v620-performance.lock
V=/opt/deepseek-v41/venv
log(){ echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/orchestrator.log"; }
restore() {
  log "[restore] begin"
  pkill -TERM -f kp_decode_opbench3.py 2>/dev/null; sleep 3; pkill -KILL -f kp_decode_opbench3.py 2>/dev/null
  for i in $(seq 1 24); do n=$(ls -A /sys/class/kfd/kfd/proc 2>/dev/null | wc -l); [ "$n" = 0 ] && break; sleep 5; done
  local deadline=$((SECONDS+900))
  while :; do
    curl -s -m3 -o /dev/null -w '%{http_code}' http://127.0.0.1:18320/health 2>/dev/null | grep -q 200 && { log "[restore] prod healthy (health 200)"; return 0; }
    systemctl --user reset-failed dsv4-c2 2>/dev/null; systemctl --user start --no-block dsv4-c2 2>/dev/null; sleep 20
    [ "$SECONDS" -ge "$deadline" ] && { log "[restore] PROD STILL DOWN after 900s - ALERT"; return 2; }
  done
}
trap restore EXIT
log "[win] stopping prod"; systemctl --user stop dsv4-c2; sleep 8
for i in $(seq 1 24); do n=$(ls -A /sys/class/kfd/kfd/proc 2>/dev/null | wc -l); [ "$n" = 0 ] && break; sleep 5; done
flock --nonblock "$LOCK" true || { log "[win] lock still held - ABORT"; exit 3; }
log "[win] running opbench3 on GPU 0"
cd /opt/deepseek-v41/model-storage/dsv4-j35-runtime
LDP=$(grep -o 'LD_LIBRARY_PATH=[^ ]*' /opt/deepseek-v41/build-history/rocm10/phase-c2/serve_c2_j35.sh | head -1 | cut -d= -f2-)
timeout 780 flock --nonblock "$LOCK" env -i HOME=/opt/deepseek-v41/host PATH=/usr/bin:/bin LD_LIBRARY_PATH="$LDP" HIP_VISIBLE_DEVICES=0 \
  GPU_MAX_HW_QUEUES=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/opt/deepseek-v41/model-storage/dsv4-j35-runtime ARM_OUT="$OUT" \
  VLLM_LOGGING_LEVEL=WARNING $V/bin/python -B $C/kp_decode_opbench3.py > "$OUT/opbench3.log" 2>&1
log "[win] opbench exit $?"
exit 0
