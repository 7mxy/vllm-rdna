#!/usr/bin/env bash
# Guarded V4.1 arm0 window: stop prod C2, boot V4.1 on :18321, correctness, c1 decode, c1-vs-c4, prefill; ALWAYS restore prod.
set -uo pipefail
A=/opt/deepseek-v41/kernels/kp_v41/arm0; T=/opt/deepseek-v41/kernels/tools
OUT=$A/out/$(date -u +%Y%m%dT%H%M%SZ); WLOG=$OUT/window.log
VENV=/opt/deepseek-v41/venv/bin/python; LOCK=/tmp/dsv4-v620-performance.lock; B=http://127.0.0.1:18321
OWN_UNIT="v41-arm-$(basename "$OUT")-$$.service"; OWN_STARTED=0; OWN_SERVER_PID=
# Serialize whole windows, including production restore. This does not take
# the performance lock while production is running.
exec 8>/tmp/dsv41-window-control.lock
flock --nonblock 8 || { echo 'Another V4.1 window is running/restoring'; exit 5; }
mkdir -p "$OUT"; ln -sfn "$OUT" "$A/out/latest"
OWNER_PROPERTIES=()
if [ -n "${V41_WINDOW_OWNER:-}" ]; then
  OWNER_PROPERTIES=("--property=BindsTo=$V41_WINDOW_OWNER" "--property=After=$V41_WINDOW_OWNER")
fi
log(){ echo "$(date -u +%FT%TZ) $*" | tee -a "$WLOG"; }
snap(){ { date -u +%FT%TZ; free -g | head -2; rocm-smi --showmeminfo vram 2>/dev/null | grep -i 'used'; } >> $OUT/mem.log 2>&1; }
wait_for_prod() {
  local deadline=$((SECONDS+${PROD_RESTORE_WAIT:-2400}))
  local snapshot property value state substate main_pid main_status main_code invocation
  local requested=0 prior_invocation= owned_invocation=
  while :; do
    if [ "$(curl -s -m3 -o /dev/null -w '%{http_code}' http://127.0.0.1:18320/health 2>/dev/null)" = 200 ]; then
      log "[restore] prod C2 healthy"
      return 0
    fi
    state= substate= main_pid= main_status= main_code= invocation=
    if snapshot=$(systemctl --user show dsv4-c2 \
        -p ActiveState -p SubState -p MainPID -p ExecMainCode -p ExecMainStatus -p InvocationID 2>/dev/null); then
      while IFS='=' read -r property value; do
        case "$property" in
          ActiveState) state=$value ;;
          SubState) substate=$value ;;
          MainPID) main_pid=$value ;;
          ExecMainCode) main_code=$value ;;
          ExecMainStatus) main_status=$value ;;
          InvocationID) invocation=$value ;;
        esac
      done <<< "$snapshot"
      if [ "$requested" = 1 ] && [ -n "$invocation" ] && [ "$invocation" != "$prior_invocation" ]; then
        owned_invocation=$invocation
        requested=0
      fi
      case "$state" in
        inactive|failed)
          systemctl --user reset-failed dsv4-c2 2>/dev/null
          prior_invocation=$invocation
          owned_invocation=
          requested=0
          if systemctl --user start --no-block dsv4-c2; then requested=1; fi
          ;;
        activating)
          # ExecStartPost only polls HTTP. Our failed boot can stay in that
          # stage until TimeoutStartSec even though the engine has exited.
          if [[ "$substate" = start-post && "$main_pid" = 0 &&
                "$main_code" =~ ^[123]$ && "$main_status" =~ ^[1-9][0-9]*$ &&
                -n "$owned_invocation" && "$invocation" = "$owned_invocation" &&
                -d /sys/class/kfd/kfd/proc ]] &&
             ! compgen -G '/sys/class/kfd/kfd/proc/[0-9]*' &&
             [ "$(systemctl --user show dsv4-c2 -p InvocationID --value)" = "$owned_invocation" ]; then
            log "[restore] owned prod boot exited (code=$main_code status=$main_status); restarting the failed activation"
            if systemctl --user stop --no-block dsv4-c2; then owned_invocation=; fi
          fi
          ;;
      esac
    fi
    if [ "$SECONDS" -ge "$deadline" ]; then
      log "[restore] PROD STILL DOWN after ${PROD_RESTORE_WAIT:-2400}s - ALERT"
      return 2
    fi
    sleep 15
  done
}
restore() {
  exec 7>/tmp/dsv41-prod-recovery.lock
  flock -w 1100 7 || { log "[restore] recovery lock timeout"; return 2; }
  log "[restore] begin"
  [ -s "$A/out/serve.log" ] && cp "$A/out/serve.log" "$OUT/serve-arm.log"   # keep the arm log (prod restore reuses serve.log)
  # A private service cgroup contains only this arm and its descendants, even
  # if a worker gets reparented. Never select another process by name/port.
  if [ "$OWN_STARTED" = 1 ] && systemctl --user is-active --quiet "$OWN_UNIT"; then systemctl --user stop "$OWN_UNIT"; fi
  for i in $(seq 1 36); do n=$(ls -A /sys/class/kfd/kfd/proc 2>/dev/null | wc -l); [ "$n" = 0 ] && break; sleep 5; done
  [ -n "$OWN_SERVER_PID" ] && rm -f "/dev/shm/kp-a2a-v41arm0-$OWN_SERVER_PID" 2>/dev/null
  # arm-owned large shm segments (expert pools 24.5 GiB/rank, route exchange, dmaar): a killed arm skips atexit and would
  # leave ~100 GB in /dev/shm (2026-11-25 18:14 prod boot failed: /dev/shm full). Remove only files no process holds open.
  for f in /dev/shm/kp-v41-epool-* /dev/shm/kp-v41-xchg-* /dev/shm/kp-v41-dmaar-*; do
    [ -e "$f" ] || continue
    fuser -s "$f" 2>/dev/null || rm -f "$f"
  done
  # let the dead workers' pinned host memory drain before prod maps its checkpoint (10:21 prod load failed on safetensors get_tensor)
  for i in $(seq 1 30); do pgrep -u m -x python >/dev/null 2>&1; [ $(free -g | awk '/Mem:/{print $3}') -lt 40 ] && break; sleep 5; done; sleep 20
  cp $A/out/serve.log $OUT/serve.log 2>/dev/null; : > $A/out/serve.log
  [ "${KEEP_PROD_DOWN:-0}" = 1 ] && { log "[restore] KEEP_PROD_DOWN=1: arm stopped, prod NOT restarted"; return 0; }
  wait_for_prod
}
finish_window() {
  local window_status=$?
  trap - EXIT
  restore || exit 10
  exit "$window_status"
}
if [ "${PROD_ALREADY_DOWN:-0}" != 1 ]; then curl -s -m3 -o /dev/null -w "%{http_code}" http://127.0.0.1:18320/health | grep -q 200 || { log "[win] prod not healthy (another window running?) - ABORT without touching anything"; exit 5; }; fi
# Refuse to stop prod during requests or while an unrelated GPU owner exists.
if [ "${PROD_ALREADY_DOWN:-0}" != 1 ]; then
  busy=$(curl -fsS -m5 http://127.0.0.1:18320/metrics | awk '/^vllm:num_requests_(running|waiting)\{/ {s+=$NF; n++} END {if(n) print s; else print "unknown"}')
  [ "$busy" = 0 ] || { log "[win] prod requests=$busy - wait for an idle window"; exit 5; }
fi
_prod_cg=$(systemctl --user show dsv4-c2 -p ControlGroup --value)
for _proc in /sys/class/kfd/kfd/proc/[0-9]*; do
  [ -d "$_proc" ] || continue
  _pid=${_proc##*/}
  [ -n "$_prod_cg" ] && grep -qF ":$_prod_cg" "/proc/$_pid/cgroup" 2>/dev/null && continue
  log "[win] unrelated GPU owner PID=$_pid - ABORT without touching it"; exit 5
done
_unit_env=()
if [ -z "${ROUTE_TEST_LIB:-}" ]; then
  /opt/deepseek-v41/venv/bin/python -I "$A/tools/window_env.py" "$A/${SERVE:-serve_v41_tune.sh}" > "$OUT/forward-env.bin" || { log "[win] environment forwarding failed before stopping prod"; exit 4; }
  mapfile -d '' -t _unit_env < "$OUT/forward-env.bin"
  _unit_env+=("--setenv=PORT=18321" "--setenv=OFFLOAD_GB=${OFFLOAD_GB:-14}" "--setenv=NO_EAGER=${NO_EAGER:-0}" "--setenv=EXTRA_ARGS=${EXTRA_ARGS:-}")
fi
if [ -s "$A/out/serve.log" ]; then cp "$A/out/serve.log" "$OUT/preexisting-serve.log"; : > "$A/out/serve.log"; fi
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
trap finish_window EXIT
if [ -n "${V41_OWNER_STATE_DIR:-}" ]; then
  mkdir -p "$V41_OWNER_STATE_DIR"
  printf '%s\n' "$OUT" > "$V41_OWNER_STATE_DIR/out-dir"
  touch "$V41_OWNER_STATE_DIR/prod-stopped"
fi
log "[win] stopping prod C2"; systemctl --user stop dsv4-c2; sleep 8
for i in $(seq 1 24); do n=$(ls -A /sys/class/kfd/kfd/proc 2>/dev/null | wc -l); [ "$n" = 0 ] && break; sleep 5; done
for i in $(seq 1 120); do flock --nonblock $LOCK true && break; [ $((i % 12)) = 0 ] && log "[win] waiting for GPU lock: $(for p in /proc/[0-9]*; do ls -l $p/fd 2>/dev/null | grep -q dsv4-v620-performance.lock && echo -n "$(basename $p):$(cat $p/comm) "; done)"; sleep 5; done; flock --nonblock $LOCK true || { log "[win] lock still held after 10 min - ABORT"; exit 3; }   # prod can take minutes to release it
snap
if [ "${PRE_BOOT_SHM_CLEAN:-1}" = 1 ]; then   # stale V4.1 shm pools/exchanges (unheld only) + require >= 110 GiB free /dev/shm
  for _try in $(seq 1 ${SHM_CLEAN_TRIES:-24}); do   # the stopped prod can hold its pools for a few minutes after KFD exit
    /opt/deepseek-v41/rebase-evidence/prod/cand3_shm_precheck.sh >> $WLOG 2>&1; _pc=$?
    [ "$_pc" = 0 ] && break; sleep 15
  done
  log "[win] shm cleanup rc=$_pc: /dev/shm free $(df --output=avail -B1G /dev/shm | tail -1) GiB, MemAvailable $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) GiB"
  [ "$_pc" = 0 ] || { log "[win] shm precheck FAIL"; exit 4; }
fi
if [ -n "${PREBOOT_KERNEL_DRIVER:-${ROUTE_TEST_LIB:-${PREBOOT_ROUTE_LIB:-}}}" ]; then
  check_cmd=("$A/../route/test_route.py" "$OUT/route-result.json" "${ROUTE_TEST_LIB:-${PREBOOT_ROUTE_LIB:-}}")
  if [ -n "${PREBOOT_KERNEL_DRIVER:-}" ]; then check_cmd=("$PREBOOT_KERNEL_DRIVER" "$OUT/kernel-results.json"); fi
  log "[win] single-GPU kernel check ${check_cmd[0]}"
  _serve_unit="$OWN_UNIT"; OWN_UNIT="v41-check-$(basename "$OUT")-$$.service"
  OWN_STARTED=1
  if [ -n "${V41_OWNER_STATE_DIR:-}" ]; then printf '%s\n' "$OWN_UNIT" > "$V41_OWNER_STATE_DIR/model-unit"; fi
  systemd-run --user --quiet --wait --collect --unit="$OWN_UNIT" --service-type=exec \
    "${OWNER_PROPERTIES[@]}" \
    --property=KillMode=control-group --property=TimeoutStopSec=45s --property=RuntimeMaxSec=${PREBOOT_RUNTIME:-600} \
    --property="StandardOutput=append:$OUT/route-test.log" --property=StandardError=inherit \
    /usr/bin/flock --no-fork --nonblock "$LOCK" /usr/bin/env HIP_VISIBLE_DEVICES=${PREBOOT_GPUS:-0} ROCR_VISIBLE_DEVICES=${PREBOOT_GPUS:-0} TRAIN_ARGS="${TRAIN_ARGS:-}" \
    /opt/deepseek-v41/venv/bin/python -B "${check_cmd[@]}"
  _rc=$?
  cat "$OUT/route-test.log"
  [ "$_rc" = 0 ] || { log "[win] routing test FAIL exit=$_rc"; exit "$_rc"; }
  log "[win] routing test PASS"
  [ -n "${ROUTE_TEST_LIB:-}" ] && exit 0
  OWN_UNIT="$_serve_unit"; OWN_STARTED=0
fi
log "[win] booting V4.1 TUNE ARM=${ARM:-?} OFFLOAD_GB=${OFFLOAD_GB:-14} NO_EAGER=${NO_EAGER:-0} EXTRA_ARGS=${EXTRA_ARGS:-}"
OWN_STARTED=1
if [ -n "${V41_OWNER_STATE_DIR:-}" ]; then printf '%s\n' "$OWN_UNIT" > "$V41_OWNER_STATE_DIR/model-unit"; fi
systemd-run --user --quiet --collect --unit="$OWN_UNIT" --service-type=exec \
  "${OWNER_PROPERTIES[@]}" \
  --property=KillMode=control-group --property=TimeoutStopSec=45s --property=RuntimeMaxSec=7200 --property=LimitMEMLOCK=infinity \
  --property="StandardOutput=append:$OUT/unit.log" --property=StandardError=inherit \
  "${_unit_env[@]}" /usr/bin/flock --no-fork --nonblock "$LOCK" /bin/bash "$A/${SERVE:-serve_v41_tune.sh}" || exit 4
OWN_SERVER_PID=$(systemctl --user show "$OWN_UNIT" -p MainPID --value)
BOOT_KERNEL_SINCE=$(date -u +%FT%TZ)
ok=0
for i in $(seq 1 ${BOOT_ITERS:-360}); do
  curl -s -m3 -o /dev/null -w '%{http_code}' $B/health 2>/dev/null | grep -q 200 && { ok=1; break; }
  systemctl --user is-active --quiet "$OWN_UNIT" || { log "[win] own serve unit exited during boot"; break; }
  if journalctl -k -b --since "$BOOT_KERNEL_SINCE" --no-pager 2>/dev/null | grep -E 'Workqueue:.*amdgpu_amdkfd_restore_userptr_worker|amdgpu_amdkfd_gpuvm_map_memory_to_gpu' >/dev/null; then
    journalctl -k -b --since "$BOOT_KERNEL_SINCE" --no-pager > "$OUT/kernel-startup.log"
    log "[win] KFD mapping stall reported by kernel - stopping arm"
    exit 8
  fi
  grep -aq 'Engine core initialization failed' $A/out/serve.log && { log "[win] engine init failed"; break; }
  avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); [ "$avail" -lt ${MIN_AVAIL_GB:-20} ] && { log "[win] host MemAvailable ${avail} GiB < ${MIN_AVAIL_GB:-20} - ABORT boot"; break; }
  [ $((i % 12)) = 0 ] && { snap; log "[win] booting... $((i*10))s; last: $(grep -vE '^\s*$' $A/out/serve.log | tail -1 | cut -c1-200)"; }
  sleep 10
done
if [ "$ok" != 1 ]; then log "[win] V4.1 did not reach health"; grep -E 'Error|error|Traceback|MISMATCH|OOM|out of memory' $A/out/serve.log | tail -15 | tee -a $WLOG; exit 4; fi
snap; log "[win] HEALTHY after $((i*10))s"
if [ -n "${CORRECTNESS_DRIVER:-}" ]; then
  log "[win] controlled correctness investigation"
  timeout ${CORRECTNESS_TIMEOUT:-1800} /opt/deepseek-v41/venv/bin/python -I "$CORRECTNESS_DRIVER" "$B" "$OUT/correctness.json" 2>&1 | tee -a "$WLOG"
  _diag_rc=$?
  log "[win] correctness investigation exit=$_diag_rc; no speed benchmarks in diagnostic mode"
  exit "$_diag_rc"
fi
grep -E 'kp-v41' $A/out/serve.log | sort | uniq -c | head -20 | tee -a $WLOG
if [ -n "${REF_OUT:-}" ]; then
  log "[win] ref capture -> $REF_OUT"
  timeout ${REF_TIMEOUT:-1800} python3 -I "$A/tools/ref_capture.py" capture "$B" "$REF_OUT" ${REF_LONG:+--long} 2>&1 | tail -3 | tee -a "$WLOG" || { log "[win] reference capture FAIL"; exit 6; }
  if [ -n "${REF_COMPARE:-}" ]; then
    python3 -I "$A/tools/ref_capture.py" compare "$REF_COMPARE" "$REF_OUT" 2>&1 | tee -a "$WLOG" || { log "[win] exactness FAIL - stopping before bench"; exit 6; }
  fi
fi
if [ -n "${LONGCTX_N:-}" ]; then
  log "[win] long-ctx bench ${LONGCTX_N}x${LONGCTX_TOK}"
  LONGCTX_KV_POOL_TOKENS=$(/opt/deepseek-v41/venv/bin/python -I -c 'import re,sys; m=re.findall(r"GPU KV cache size: ([\d,]+) tokens",open(sys.argv[1],errors="replace").read()); print(m[-1].replace(",", "") if m else 0)' "$A/out/serve.log")
  export LONGCTX_KV_POOL_TOKENS
  timeout ${LONGCTX_TIMEOUT:-1800} python3 -I "${LONGCTX_DRIVER:-$A/long_ctx_bench.py}" "$B" "$OUT/longctx.json" "$LONGCTX_N" "$LONGCTX_TOK" "${LONGCTX_GEN:-256}" 2>&1 | tail -8 | tee -a "$WLOG" || { log "[win] long-context gate FAIL"; exit 9; }
fi
if [ "${PPL:-0}" = 1 ]; then log "[win] perplexity"; timeout 1800 python3 -I /opt/deepseek-v41/kernels/kp_v41/arm0/ppl.py $B $OUT/ppl.json 2>&1 | tail -5 | tee -a $WLOG; fi
if [ -n "${PROBE:-}" ]; then log "[win] probe"; timeout ${PROBE_TIMEOUT:-3600} python3 -I /opt/deepseek-v41/kernels/kp_v41/quality/recall_probe.py $B/v1 dsv4-flash $OUT/probe.json ${PROBE_SIZES:-40 200 800} 2>&1 | tail -30 | tee -a $WLOG; fi
if [ -n "${EVAL_LABEL:-}" ]; then log "[win] quality eval $EVAL_LABEL"; bash /opt/deepseek-v41/kernels/kp_v41/quality/run_quality.sh $EVAL_LABEL $B/v1 dsv4-flash 2>&1 | tail -80 | tee -a $WLOG; elif [ "${PROFILE:-0}" = 1 ]; then log "[win] profile"; timeout 1800 $VENV -B $A/v41_profile.py $B 2>&1 | tee -a $WLOG; sleep 60; ls -la ${PROF_DIR:-$A/prof} | tail -5 | tee -a $WLOG; else
log "[win] quick bench"
timeout ${BENCH_TIMEOUT:-1800} $VENV -B $A/v41_quick_bench.py $B $OUT/quick.json 2>&1 | tee -a $WLOG || { log "[win] quick bench FAIL"; exit 7; }
grep -aE 'kp-v41.*(MISMATCH|reduce_scatter|split|hotcold)' $A/out/serve.log | sort | uniq -c | head -30 | tee -a $WLOG
[ -n "${MOE_HIST:-}" ] && ls -la ${MOE_HIST} | tee -a $WLOG
fi
snap; log "[win] done"
