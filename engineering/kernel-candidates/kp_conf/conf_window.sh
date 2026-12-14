#!/usr/bin/env bash
# Guarded confidence-calibration window. Stops prod (PROD_MODE=systemd: unit dsv4-c2 | docker: container dsv4-flash-c2),
# serves J35 + kp_conf_diag on :18321 under the GPU lock, runs conf_driver.py, ALWAYS restores prod to health 200.
# Hard wall cap WALL (s). Usage: PROD_MODE=systemd|docker bash conf_window.sh
set -u
C=/opt/deepseek-v41/kernels/kp_conf
OUT=$C/out/run-$(date -u +%Y%m%dT%H%M%SZ); mkdir -p "$OUT"
VENV=/opt/deepseek-v41/venv/bin/python
LOCK=/tmp/dsv4-v620-performance.lock
PROD_MODE=${PROD_MODE:?set PROD_MODE=systemd|docker}
WALL=${WALL:-2700}
log(){ echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/orchestrator.log"; }
prod_stop(){ if [ "$PROD_MODE" = docker ]; then docker stop -t 60 dsv4-flash-c2 >/dev/null; else systemctl --user stop dsv4-c2; fi; }
prod_start(){ if [ "$PROD_MODE" = docker ]; then docker start dsv4-flash-c2 >/dev/null 2>&1; else
  systemctl --user reset-failed dsv4-c2 2>/dev/null; systemctl --user start --no-block dsv4-c2 2>/dev/null; fi; }
restore() {
  log "[restore] begin"
  for sig in TERM TERM KILL; do
    for p in $(pgrep -f 'port 18321' 2>/dev/null); do kill -$sig "$p" 2>/dev/null; done; sleep 4
  done
  for i in $(seq 1 24); do n=$(ls -A /sys/class/kfd/kfd/proc 2>/dev/null | wc -l); [ "$n" = 0 ] && break; sleep 5; done
  local deadline=$((SECONDS+900))
  while :; do
    if curl -s -m3 -o /dev/null -w '%{http_code}' http://127.0.0.1:18320/health 2>/dev/null | grep -q 200; then
      log "[restore] prod healthy (health 200)"; return 0; fi
    prod_start; sleep 20
    [ "$SECONDS" -ge "$deadline" ] && { log "[restore] PROD STILL DOWN after 900s - ALERT"; return 2; }
  done
}
trap restore EXIT
if [ "$(ls /proc/loadavg >/dev/null; cut -d. -f1 /proc/loadavg)" -ge 10 ]; then log "[win] load too high - ABORT"; trap - EXIT; exit 4; fi
log "[win] stopping prod ($PROD_MODE)"; prod_stop; sleep 8
for i in $(seq 1 24); do n=$(ls -A /sys/class/kfd/kfd/proc 2>/dev/null | wc -l); [ "$n" = 0 ] && break; sleep 5; done
if ! flock --nonblock "$LOCK" true; then log "[win] lock still held - ABORT"; exit 3; fi
log "[win] booting J35 + conf diag on :18321"
setsid bash -c "exec flock --no-fork --nonblock $LOCK env CONF_OUT=$OUT LOG=$OUT/window-serve.log PORT=18321 bash $C/serve_window_conf.sh" >/dev/null 2>&1 &
( sleep "$WALL"; log "[watchdog] wall cap hit"; kill -TERM $$ ) & WD=$!
ok=0
for i in $(seq 1 100); do
  curl -s -m3 -o /dev/null -w '%{http_code}' http://127.0.0.1:18321/health 2>/dev/null | grep -q 200 && { ok=1; break; }
  pgrep -f 'port 18321' >/dev/null || { log "[win] serve died during boot"; break; }
  sleep 10
done
if [ "$ok" = 1 ]; then
  log "[win] healthy; driving"
  "$VENV" -B $C/conf_driver.py http://127.0.0.1:18321 "$OUT/driver.json" 2>&1 | tee -a "$OUT/orchestrator.log" || true
else
  log "[win] serve did NOT reach health (see window-serve.log)"
fi
kill $WD 2>/dev/null
log "[win] done; restoring prod via trap"
exit 0
