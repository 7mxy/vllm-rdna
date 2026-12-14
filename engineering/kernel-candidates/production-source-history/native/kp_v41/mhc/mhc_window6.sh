#!/usr/bin/env bash
# Guarded short window: stop prod C2, run the single-GPU kp_mhc m3 micro-benchmark (G16) on GPU0, ALWAYS restore prod.
set -u
G=/opt/deepseek-v41/kernels/kp_v41/mhc; OUT=$G/bench-out; mkdir -p $OUT; WLOG=$OUT/window.log
LOCK=/tmp/dsv4-v620-performance.lock
log(){ echo "$(date -u +%FT%TZ) $*" | tee -a "$WLOG"; }
restore() {
  log "[restore] begin"
  for i in $(seq 1 24); do n=$(ls -A /sys/class/kfd/kfd/proc 2>/dev/null | wc -l); [ "$n" = 0 ] && break; sleep 5; done
  local deadline=$((SECONDS+900))
  while :; do
    curl -s -m3 -o /dev/null -w '%{http_code}' http://127.0.0.1:18320/health 2>/dev/null | grep -q 200 && { log "[restore] prod C2 healthy"; return 0; }
    st=$(systemctl --user is-active dsv4-c2 2>/dev/null)
    if [ "$st" != active ] && [ "$st" != activating ]; then systemctl --user reset-failed dsv4-c2 2>/dev/null; systemctl --user start --no-block dsv4-c2; fi
    sleep 15; [ "$SECONDS" -ge "$deadline" ] && { log "[restore] PROD STILL DOWN - ALERT"; return 2; }
  done
}
curl -s -m3 -o /dev/null -w "%{http_code}" http://127.0.0.1:18320/health | grep -q 200 || { log "[win] prod not healthy - ABORT"; exit 5; }
trap restore EXIT
log "[win] stopping prod C2"; systemctl --user stop dsv4-c2; sleep 8
for i in $(seq 1 24); do n=$(ls -A /sys/class/kfd/kfd/proc 2>/dev/null | wc -l); [ "$n" = 0 ] && break; sleep 5; done
flock --nonblock $LOCK true || { log "[win] lock held - ABORT"; exit 3; }
LDP=$(grep -oE "LD_LIBRARY_PATH=[^ ]+" /opt/deepseek-v41/build-history/rocm10/phase-c2/serve_c2_j34.sh | head -1 | cut -d= -f2)
flock --nonblock $LOCK timeout 600 env -i HOME=/opt/deepseek-v41/host PATH=/usr/bin:/bin HIP_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=$LDP \
  /opt/deepseek-v41/venv/bin/python -B $G/bench_mhc6.py $G/build/m6dbg/kp_mhc_m6dbg.so $OUT/g16-$(date -u +%H%M%S).json 2>&1 | tail -40 | tee -a $WLOG
log "[win] rc=${PIPESTATUS[0]}"
