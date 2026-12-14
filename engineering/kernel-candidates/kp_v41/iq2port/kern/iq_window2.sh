#!/usr/bin/env bash
# Guarded single-GPU kp_iq test window: stop prod C2, take the GPU lock, run test_kp_iq.py on GPU 0, release lock, restore prod.
set -u
K=/opt/deepseek-v41/kernels/kp_v41/iq2port/kern; LOCK=/tmp/dsv4-v620-performance.lock
OUT=$K/out/$(date -u +%Y%m%dT%H%M%SZ); mkdir -p $OUT; L=$OUT/window.log
log(){ echo "$(date -u +%FT%TZ) $*" | tee -a $L; }
restore(){
  exec 9>&-
  for i in $(seq 1 60); do curl -s -m3 -o /dev/null -w '%{http_code}' http://127.0.0.1:18320/health | grep -q 200 && { log "[restore] prod C2 healthy"; return 0; }
    st=$(systemctl --user is-active dsv4-c2); if [ "$st" != active ] && [ "$st" != activating ]; then systemctl --user reset-failed dsv4-c2; systemctl --user start --no-block dsv4-c2; fi; sleep 15; done
  log "[restore] PROD STILL DOWN - ALERT"; return 2; }
curl -s -m3 -o /dev/null -w '%{http_code}' http://127.0.0.1:18320/health | grep -q 200 || { log "ABORT: prod not healthy (another window?)"; exit 5; }
trap restore EXIT
log "stopping prod C2"; systemctl --user stop dsv4-c2; sleep 8
for i in $(seq 1 24); do [ "$(ls -A /sys/class/kfd/kfd/proc | wc -l)" = 0 ] && break; sleep 5; done
exec 9>"$LOCK"; for i in $(seq 1 60); do flock -n 9 && break; sleep 5; done; flock -n 9 || { log "ABORT: lock held"; exit 3; }
log "test ${LIB:-k1}"
HIP_VISIBLE_DEVICES=0 timeout ${TEST_TIMEOUT:-1200} /opt/deepseek-v41/venv/bin/python -B $K/${TEST:-test_kp_iq.py} $OUT/result.json ${LIB:-} 2>&1 | tee -a $L | tail -8
log "done"
