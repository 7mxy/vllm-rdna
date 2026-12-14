#!/usr/bin/env bash
# Guarded measurement window: stop prod C2, boot a port-18321 serve that mirrors prod J34 + the
# kp_indexer_timing hook, drive a few prefills to record indexer-vs-attn GPU ms, then ALWAYS restore
# prod C2 (drains KFD GPU procs, retries dsv4-c2 until health 200). Measurement-only; bit-exact serve.
set -u
IDXDIR=/opt/deepseek-v41/kernels/kp_shardq/idxtime-out
SERVE=/opt/deepseek-v41/kernels/kp_shardq/serve_window_idxtime.sh
DRIVER=/opt/deepseek-v41/kernels/tools/idxtime_driver.py
VENV=/opt/deepseek-v41/venv/bin/python
LOCK=/tmp/dsv4-v620-performance.lock
WLOG=$IDXDIR/orchestrator.log
mkdir -p "$IDXDIR"
rm -f "$IDXDIR"/idxtime-pid*.json "$IDXDIR"/idxtime-summary.json 2>/dev/null || true
log(){ echo "$(date -u +%FT%TZ) $*" | tee -a "$WLOG"; }

restore() {
  log "[restore] begin"
  # 1) kill the window serve + its engine workers (prod is stopped here, so killing EngineCore is safe)
  for sig in TERM TERM KILL; do
    for p in $(pgrep -f 'port 18321' 2>/dev/null); do kill -$sig "$p" 2>/dev/null; done
    sleep 4
  done
  # 2) wait for GPU (KFD) procs to drain; then force-kill any stray EngineCore (still no prod yet)
  for i in $(seq 1 24); do
    n=$(ls -A /sys/class/kfd/kfd/proc 2>/dev/null | wc -l)
    [ "$n" = 0 ] && break
    sleep 5
  done
  for p in $(pgrep -f 'VLLM::EngineCore' 2>/dev/null); do kill -9 "$p" 2>/dev/null; done
  sleep 4
  # 3) start prod C2 with retries until health 200
  local deadline=$((SECONDS+600))
  while :; do
    if curl -s -m3 -o /dev/null -w '%{http_code}' http://127.0.0.1:18320/health 2>/dev/null | grep -q 200; then
      log "[restore] prod C2 healthy (health 200)"; return 0
    fi
    systemctl --user is-failed -q dsv4-c2 && systemctl --user reset-failed dsv4-c2
    systemctl --user start --no-block dsv4-c2 2>/dev/null
    sleep 15
    [ "$SECONDS" -ge "$deadline" ] && { log "[restore] PROD STILL DOWN after 600s — ALERT"; return 2; }
  done
}
trap restore EXIT

log "[win] stopping prod C2"
systemctl --user stop dsv4-c2
sleep 8
# confirm the perf lock is free (prod released it); --nonblock fails fast if not, so we never contend GPUs
if ! flock --nonblock "$LOCK" true; then
  log "[win] perf lock still held after stopping C2 — ABORT (will restore prod)"; exit 3
fi
log "[win] booting window serve on :18321 (mirrors prod J34 + timing hook)"
setsid bash -c "exec flock --no-fork --nonblock $LOCK env PORT=18321 bash $SERVE" >/dev/null 2>&1 &
SVPID=$!
# wait for health on :18321 (cold compile can take minutes; cap ~15 min)
ok=0
for i in $(seq 1 90); do
  if curl -s -m3 -o /dev/null -w '%{http_code}' http://127.0.0.1:18321/health 2>/dev/null | grep -q 200; then ok=1; break; fi
  sleep 10
done
if [ "$ok" = 1 ]; then
  log "[win] window healthy; running idxtime driver"
  "$VENV" -B "$DRIVER" http://127.0.0.1:18321 "$IDXDIR" 2>&1 | tee -a "$WLOG"
  log "[win] driver finished"
else
  log "[win] window serve did NOT reach health in time; skipping driver (see window-serve.log)"
fi
log "[win] window work done; restoring prod via trap"
exit 0
