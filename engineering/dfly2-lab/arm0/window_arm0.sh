#!/usr/bin/env bash
# Guarded V4.1 arm0 window: stop prod C2, boot V4.1 on :18321, correctness, c1 decode, c1-vs-c4, prefill; ALWAYS restore prod.
set -u
A=/opt/deepseek-v41/kernels/kp_v41/arm0; T=/opt/deepseek-v41/kernels/tools
OUT=$A/out/$(date -u +%Y%m%dT%H%M%SZ); mkdir -p $OUT; WLOG=$OUT/window.log; ln -sfn $OUT $A/out/latest
VENV=/opt/deepseek-v41/venv/bin/python; LOCK=/tmp/dsv4-v620-performance.lock; B=http://127.0.0.1:18321
log(){ echo "$(date -u +%FT%TZ) $*" | tee -a "$WLOG"; }
snap(){ { date -u +%FT%TZ; free -g | head -2; rocm-smi --showmeminfo vram 2>/dev/null | grep -i 'used'; } >> $OUT/mem.log 2>&1; }
restore() {
  log "[restore] begin"
  for sig in TERM TERM KILL; do for p in $(pgrep -f 'port 18321' 2>/dev/null); do kill -$sig "$p" 2>/dev/null; done; sleep 5; done
  for p in $(pgrep -f 'VLLM::EngineCore' 2>/dev/null); do kill -9 "$p" 2>/dev/null; done
  for i in $(seq 1 36); do n=$(ls -A /sys/class/kfd/kfd/proc 2>/dev/null | wc -l); [ "$n" = 0 ] && break; sleep 5; done
  rm -f /dev/shm/kp-a2a-v41arm0-* 2>/dev/null
  cp $A/out/serve.log $OUT/serve.log 2>/dev/null; : > $A/out/serve.log
  local deadline=$((SECONDS+900))
  while :; do
    curl -s -m3 -o /dev/null -w '%{http_code}' http://127.0.0.1:18320/health 2>/dev/null | grep -q 200 && { log "[restore] prod C2 healthy"; return 0; }
    st=$(systemctl --user is-active dsv4-c2 2>/dev/null)
    if [ "$st" != active ] && [ "$st" != activating ]; then systemctl --user reset-failed dsv4-c2 2>/dev/null; systemctl --user start --no-block dsv4-c2; fi
    sleep 15
    [ "$SECONDS" -ge "$deadline" ] && { log "[restore] PROD STILL DOWN after 900s - ALERT"; return 2; }
  done
}
curl -s -m3 -o /dev/null -w "%{http_code}" http://127.0.0.1:18320/health | grep -q 200 || { log "[win] prod not healthy (another window running?) - ABORT without touching anything"; exit 5; }
trap restore EXIT
log "[win] stopping prod C2"; systemctl --user stop dsv4-c2; sleep 8
for i in $(seq 1 24); do n=$(ls -A /sys/class/kfd/kfd/proc 2>/dev/null | wc -l); [ "$n" = 0 ] && break; sleep 5; done
flock --nonblock $LOCK true || { log "[win] lock still held - ABORT"; exit 3; }
snap
log "[win] booting V4.1 arm0 (OFFLOAD_GB=${OFFLOAD_GB:-14})"
setsid bash -c "exec flock --no-fork --nonblock $LOCK env PORT=18321 OFFLOAD_GB=${OFFLOAD_GB:-14} bash $A/serve_v41_arm0.sh" >/dev/null 2>&1 &
ok=0
for i in $(seq 1 240); do
  curl -s -m3 -o /dev/null -w '%{http_code}' $B/health 2>/dev/null | grep -q 200 && { ok=1; break; }
  pgrep -f 'port 18321' >/dev/null || { log "[win] serve process exited during boot"; break; }
  [ $((i % 12)) = 0 ] && { snap; log "[win] booting... $((i*10))s; last: $(grep -vE '^\s*$' $A/out/serve.log | tail -1 | cut -c1-200)"; }
  sleep 10
done
if [ "$ok" != 1 ]; then log "[win] V4.1 did not reach health"; grep -E 'Error|error|Traceback|MISMATCH|OOM|out of memory' $A/out/serve.log | tail -15 | tee -a $WLOG; exit 4; fi
snap; log "[win] HEALTHY after $((i*10))s"
grep -E 'kp-v41' $A/out/serve.log | sort | uniq -c | head -20 | tee -a $WLOG
log "[win] correctness"
timeout 2400 $VENV -B $A/v41_correctness.py $B $OUT/correctness.json 2>&1 | tee -a $WLOG
grep -E 'kp-v41.*(selfcheck|MISMATCH|reduce_scatter)' $A/out/serve.log | sort | uniq -c | head -30 | tee -a $WLOG
if grep -q '"sanity_ok": [1-9]' $WLOG; then
  log "[win] c1 real decode"; timeout 1500 $VENV -B $T/real_decode_probe.py $B 2>&1 | tail -6 | tee -a $WLOG
  log "[win] c1 vs c4"; timeout 1800 $VENV -B $T/c1_vs_c4.py $B $OUT/c1vsc4.json 2000 128 2>&1 | tail -6 | tee -a $WLOG
  for n in 4000 16000; do log "[win] prefill $n"; timeout 1500 $VENV -B $T/prefill_probe.py $B $n 2>&1 | tail -2 | tee -a $WLOG; done
else
  log "[win] sanity failed -> skipping speed"
fi
snap; log "[win] done"
