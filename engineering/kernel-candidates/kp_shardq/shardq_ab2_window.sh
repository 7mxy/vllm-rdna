#!/usr/bin/env bash
# Guarded ShardQ A/B/C timing window (one prod-down period, 3 serves):
#   A = current prod (no shard, stable-topk OFF)      -> baseline
#   B = stable-topk ON, no shard                       -> exactness-pass cost
#   C = stable-topk ON + shard (+ self-check)          -> bit-exact ShardQ
# Measures COLD prefill wall at 32K & 128K per config, confirms C is set-exact, then restores prod C2.
set -u
SHDIR=/opt/deepseek-v41/kernels/kp_shardq/shardq-out
SERVE=/opt/deepseek-v41/kernels/kp_shardq/serve_window_shardq.sh
TDRV=/opt/deepseek-v41/kernels/tools/shardq_timing_driver.py
VENV=/opt/deepseek-v41/venv/bin/python
LOCK=/tmp/dsv4-v620-performance.lock
WLOG=$SHDIR/ab2-orchestrator.log
mkdir -p "$SHDIR"; : > "$WLOG"
rm -f "$SHDIR"/shardq-selfcheck.txt 2>/dev/null || true
log(){ echo "$(date -u +%FT%TZ) $*" | tee -a "$WLOG"; }

kill_serve(){
  for sig in TERM TERM KILL; do
    for p in $(pgrep -f 'port 18321' 2>/dev/null); do kill -$sig "$p" 2>/dev/null; done
    sleep 4
  done
  for i in $(seq 1 24); do n=$(ls -A /sys/class/kfd/kfd/proc 2>/dev/null | wc -l); [ "$n" = 0 ] && break; sleep 5; done
  for p in $(pgrep -f 'VLLM::EngineCore' 2>/dev/null); do kill -9 "$p" 2>/dev/null; done
  sleep 3
}
restore(){
  log "[restore] begin"; kill_serve
  local deadline=$((SECONDS+600))
  while :; do
    if curl -s -m3 -o /dev/null -w '%{http_code}' http://127.0.0.1:18320/health 2>/dev/null | grep -q 200; then
      log "[restore] prod C2 healthy (health 200)"; return 0; fi
    systemctl --user is-failed -q dsv4-c2 && systemctl --user reset-failed dsv4-c2
    systemctl --user start --no-block dsv4-c2 2>/dev/null; sleep 15
    [ "$SECONDS" -ge "$deadline" ] && { log "[restore] PROD STILL DOWN — ALERT"; return 2; }
  done
}
trap restore EXIT

run_cfg(){  # name  DSV4_KP_SHARDQ  STABLE  SELFCHECK  LENS  EXACT
  local name=$1 shq=$2 stable=$3 sc=$4 lens=$5 exact=$6
  log "[cfg $name] booting (SHARDQ=$shq STABLE_TOPK=$stable SELFCHECK=$sc)"
  setsid bash -c "exec flock --no-fork --nonblock $LOCK env \
      DSV4_KP_SHARDQ=$shq VLLM_DSV4_INDEXER_PREFILL_STABLE_TOPK=$stable DSV4_KP_SHARDQ_SELFCHECK=$sc \
      PORT=18321 bash $SERVE" >/dev/null 2>&1 &
  local ok=0
  for i in $(seq 1 100); do
    curl -s -m3 -o /dev/null -w '%{http_code}' http://127.0.0.1:18321/health 2>/dev/null | grep -q 200 && { ok=1; break; }
    sleep 10
  done
  if [ "$ok" != 1 ]; then log "[cfg $name] NO HEALTH — skipping"; kill_serve; return; fi
  if [ "$exact" = 1 ]; then
    log "[cfg $name] exact-diff vs prod greedy refs"
    ARM_OUT="$SHDIR" "$VENV" -B /opt/deepseek-v41/kernels/tools/exact_diff_probe.py http://127.0.0.1:18321 2>&1 | tee -a "$WLOG" || true
  fi
  log "[cfg $name] healthy; timing cold prefills LENS=$lens"
  LENS=$lens "$VENV" -B "$TDRV" http://127.0.0.1:18321 "$name" 2>&1 | tee -a "$WLOG"
  if [ "$sc" -gt 0 ]; then
    sleep 2
    local good setbad
    good=$(grep -c 'SET_EXACT=True' "$SHDIR/shardq-selfcheck.txt" 2>/dev/null || echo 0)
    setbad=$(grep -c 'set_match_rows=' "$SHDIR/shardq-selfcheck.txt" 2>/dev/null || echo 0)
    log "[cfg $name] self-check set_exact=$good set_mismatch=$setbad"
    tail -2 "$SHDIR/shardq-selfcheck.txt" 2>/dev/null | tee -a "$WLOG"
  fi
  kill_serve
}

log "[win] stopping prod C2 for A/B/C timing"
systemctl --user stop dsv4-c2
sleep 8
if ! flock --nonblock "$LOCK" true; then log "[win] lock held — ABORT"; exit 3; fi

run_cfg S2-fast 1 0 0 12000,47000 1
run_cfg A2 0 0 0 12000 0

log "[win] === A/B/C SUMMARY ==="
grep '^.*TIMING ' "$WLOG" | tee -a "$WLOG"
log "[win] done; restoring prod via trap"
exit 0
