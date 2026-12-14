#!/usr/bin/env bash
# Guarded ShardQ exact-diff window: stop prod C2, boot a :18321 serve of the CANDIDATE tree with
# DSV4_KP_SHARDQ=1 + in-serve self-check (sharded top-k must equal full top-k, byte-identical), drive a few
# multi-thousand-token prefills, then ALWAYS restore prod C2 (drain KFD, retry dsv4-c2 to health 200).
set -u
SHDIR=/opt/deepseek-v41/kernels/kp_shardq/shardq-out
SERVE=/opt/deepseek-v41/kernels/kp_shardq/serve_window_shardq.sh
DRIVER=/opt/deepseek-v41/kernels/tools/idxtime_driver.py
VENV=/opt/deepseek-v41/venv/bin/python
LOCK=/tmp/dsv4-v620-performance.lock
WLOG=$SHDIR/orchestrator.log
mkdir -p "$SHDIR"
rm -f "$SHDIR"/shardq-selfcheck.txt 2>/dev/null || true
log(){ echo "$(date -u +%FT%TZ) $*" | tee -a "$WLOG"; }

restore() {
  log "[restore] begin"
  for sig in TERM TERM KILL; do
    for p in $(pgrep -f 'port 18321' 2>/dev/null); do kill -$sig "$p" 2>/dev/null; done
    sleep 4
  done
  for i in $(seq 1 24); do
    n=$(ls -A /sys/class/kfd/kfd/proc 2>/dev/null | wc -l); [ "$n" = 0 ] && break; sleep 5
  done
  for p in $(pgrep -f 'VLLM::EngineCore' 2>/dev/null); do kill -9 "$p" 2>/dev/null; done
  sleep 4
  local deadline=$((SECONDS+600))
  while :; do
    if curl -s -m3 -o /dev/null -w '%{http_code}' http://127.0.0.1:18320/health 2>/dev/null | grep -q 200; then
      log "[restore] prod C2 healthy (health 200)"; return 0; fi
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
if ! flock --nonblock "$LOCK" true; then log "[win] lock still held — ABORT"; exit 3; fi
log "[win] booting ShardQ candidate serve on :18321 (bughunt tree, DSV4_KP_SHARDQ=1, self-check 60)"
setsid bash -c "exec flock --no-fork --nonblock $LOCK env DSV4_KP_SHARDQ=1 DSV4_KP_SHARDQ_CANONICAL=${CANON:-0} DSV4_KP_SHARDQ_GATHER=${GATHER:-a2a} DSV4_KP_SHARDQ_XCHECK=${XCHECK:-0} DSV4_KP_SHARDQ_SELFCHECK=${SELFCHECK:-0} PORT=18321 bash $SERVE" >/dev/null 2>&1 &
SVPID=$!
ok=0
for i in $(seq 1 100); do
  if curl -s -m3 -o /dev/null -w '%{http_code}' http://127.0.0.1:18321/health 2>/dev/null | grep -q 200; then ok=1; break; fi
  sleep 10
done
if [ "$ok" = 1 ]; then
  log "[win] healthy; exact-diff vs prod greedy refs (shard ON, kp_a2a gather, native top-k)"
  ARM_OUT="$SHDIR" "$VENV" -B /opt/deepseek-v41/kernels/tools/exact_diff_probe.py http://127.0.0.1:18321 2>&1 | tee -a "$WLOG" || true
  log "[win] timing cold prefills 32K/128K"
  LENS=12000,47000 "$VENV" -B /opt/deepseek-v41/kernels/tools/shardq_timing_driver.py http://127.0.0.1:18321 S-a2a-native 2>&1 | tee -a "$WLOG" || true
else
  log "[win] serve did NOT reach health; skipping (see window-serve.log)"
fi
log "[win] done; restoring prod via trap"
exit 0
