#!/usr/bin/env bash
# Hang watcher for a V4.1 arm window. When serve.log shows "Avg generation throughput: 0.0" with Running > 0 on 3 consecutive
# logger lines (~30 s), send SIGUSR1 (faulthandler stack dump into serve.log) to the ARM's own VLLM workers only, once, then
# also snapshot py-spy-free info (/proc wchan) into the window dir. Never touches prod: only PIDs descending from the process
# whose args contain 'port 18321'. Usage: tools/hang_watch.sh <window_dir> &   (exits when the window's restore begins)
set -u
W=$1; S=/opt/deepseek-v41/kernels/kp_v41/arm0/out/serve.log; OUT=$W/hang; dumped=0
arm_pids(){
  local root; root=$(ps -eo pid,args | awk '/port 18321/ && /vllm/ && !/awk/ {print $1; exit}'); [ -z "$root" ] && return
  # all descendants of root
  local q="$root" all=""
  while [ -n "$q" ]; do local nq=""; for p in $q; do all="$all $p"; nq="$nq $(ps -o pid= --ppid $p)"; done; q=$(echo $nq); done
  echo $all
}
while :; do
  grep -q 'restore\] begin' $W/window.log 2>/dev/null && exit 0
  z=$(grep -a 'Avg generation throughput' $S 2>/dev/null | tail -3 | grep -c 'generation throughput: 0.0 tokens/s, Running: [1-9]')
  # dead engine: EngineDeadError in the log, or health non-200 three checks in a row once the server had been healthy
  dead=0; grep -aq 'EngineDeadError\|RPC call to .* timed out' $S 2>/dev/null && dead=1
  if grep -q 'HEALTHY after' $W/window.log 2>/dev/null; then
    h=$(curl -s -m5 -o /dev/null -w '%{http_code}' http://127.0.0.1:18321/health); [ "$h" = 200 ] && bad=0 || bad=$(( ${bad:-0} + 1 )); [ ${bad:-0} -ge 3 ] && dead=1
  fi
  # no progress: no request finished for STALL_MIN minutes while requests are running (4096-token cap at ~3 tok/s/slot = ~23 min max)
  fin=$(curl -s -m5 http://127.0.0.1:18321/metrics 2>/dev/null | awk '/^vllm:request_success_total/ {s+=$NF} END{print int(s)}')
  run=$(curl -s -m5 http://127.0.0.1:18321/metrics 2>/dev/null | awk '/^vllm:num_requests_running/ {print int($NF)}')
  if [ -n "$fin" ] && [ "$fin" != "${lastfin:-x}" ]; then lastfin=$fin; lastt=$SECONDS; fi
  [ "${run:-0}" -eq 0 ] && lastt=$SECONDS   # the stall clock only runs while requests are in flight (17:44Z false trip at eval start)
  [ "${run:-0}" -gt 0 ] && [ $((SECONDS - ${lastt:-$SECONDS})) -ge $(( ${STALL_MIN:-30} * 60 )) ] && { echo "$(date -u +%FT%TZ) STALL: no request finished in ${STALL_MIN:-30} min" | tee -a $W/window.log; dead=1; }
  if { [ "$z" = 3 ] || [ $dead = 1 ]; } && [ $dumped = 0 ]; then
    mkdir -p $OUT; echo "$(date -u +%FT%TZ) HANG detected" | tee -a $W/window.log
    for p in $(arm_pids); do
      c=$(cat /proc/$p/comm 2>/dev/null); echo "$p $c $(cat /proc/$p/wchan 2>/dev/null) $(awk '/^State/{print $2}' /proc/$p/status 2>/dev/null)" >> $OUT/procs.txt
      case "$c" in VLLM::*) kill -USR1 $p 2>/dev/null;; esac
    done
    rocm-smi --showuse --showmemuse > $OUT/rocm-smi.txt 2>&1
    sleep 20; grep -an 'Thread 0x\|File "' $S | tail -400 > $OUT/stacks.txt
    dumped=1; echo "$(date -u +%FT%TZ) HANG stacks -> $OUT; stopping eval so the window restores prod" | tee -a $W/window.log
    bash /opt/deepseek-v41/kernels/kp_v41/quality/stop_eval.sh
  fi
  sleep 10
done
