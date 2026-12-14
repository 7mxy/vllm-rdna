#!/usr/bin/env bash
# Guarded llama.cpp quality window for full-expert V4.1 GGUF (default: GSQ-RCO IQ2_XS) on 4xV620.
# Stops prod C2, takes the GPU lock, runs llama-server in a container on :18322, runs run_quality.sh, ALWAYS stops the
# container and restores prod C2. Usage:
#   LABEL=iq2xs-llamacpp NCPUMOE=20 ./window_llamacpp_quality.sh          # full quality run
#   LABEL=iq2xs-smoke SMOKE=1 NCPUMOE=20 ./window_llamacpp_quality.sh     # boot + 1 chat + timing only
# Env: GGUFDIR, SHARD1, NCPUMOE (layers whose experts stay in RAM; lower = more in VRAM), CTX (total, split over 4 slots).
set -u
Q=/opt/deepseek-v41/kernels/kp_v41/quality
IMG=local/llama.cpp-dsv4-v620-rocm:gfx1030-v41-b11870
GGUFDIR=${GGUFDIR:-/opt/deepseek-v41/cold-storage/models/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS}
SHARD1=${SHARD1:-DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00006.gguf}
NAME=v41-quality-llamacpp; PORT=18322; LOCK=/tmp/dsv4-v620-performance.lock
LABEL=${LABEL:-iq2xs-llamacpp}
OUT=$Q/window-$LABEL-$(date -u +%Y%m%dT%H%M%SZ); mkdir -p $OUT; WLOG=$OUT/window.log
log(){ echo "$(date -u +%FT%TZ) $*" | tee -a "$WLOG"; }
restore(){
  log "[restore] stopping container $NAME"
  docker logs "$NAME" > $OUT/server.log 2>&1
  docker stop -t 30 "$NAME" >/dev/null 2>&1; docker rm -f "$NAME" >/dev/null 2>&1
  for i in $(seq 1 36); do [ "$(ls -A /sys/class/kfd/kfd/proc 2>/dev/null | wc -l)" = 0 ] && break; sleep 5; done
  exec 9>&-   # release the GPU lock BEFORE restarting prod (prod ExecStart uses flock --nonblock on the same lock; 15:05Z failure)
  local deadline=$((SECONDS+900))
  while :; do
    curl -s -m3 -o /dev/null -w '%{http_code}' http://127.0.0.1:18320/health 2>/dev/null | grep -q 200 && { log "[restore] prod C2 healthy"; return 0; }
    st=$(systemctl --user is-active dsv4-c2 2>/dev/null)
    if [ "$st" != active ] && [ "$st" != activating ]; then systemctl --user reset-failed dsv4-c2 2>/dev/null; systemctl --user start --no-block dsv4-c2; fi
    sleep 15
    [ "$SECONDS" -ge "$deadline" ] && { log "[restore] PROD STILL DOWN after 900s - ALERT"; return 2; }
  done
}
[ -f "$GGUFDIR/$SHARD1" ] || { log "ABORT: $GGUFDIR/$SHARD1 missing"; exit 2; }
# shard 00006 = absolute symlink to the shared Engram GGUF (DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf, 110 GB); ENGRAM_DIR is bind-mounted at the same path
[ -e "$GGUFDIR/${SHARD1/00001-of/00006-of}" ] || { log "ABORT: Engram shard 00006 symlink missing or dangling"; exit 2; }
n=$(ls $GGUFDIR/*.gguf 2>/dev/null | wc -l); [ "$n" -ge 6 ] || { log "ABORT: only $n gguf shards (download incomplete?)"; exit 2; }
ps -eo args | grep -v grep | grep -q "hf download ISTA-DASLab" && { log "ABORT: IQ2_XS hf download still running"; exit 2; }
curl -s -m3 -o /dev/null -w "%{http_code}" http://127.0.0.1:18320/health | grep -q 200 || { log "ABORT: prod C2 not healthy (another window running?) - not touching anything"; exit 5; }
trap restore EXIT
log "[win] stopping prod C2"; systemctl --user stop dsv4-c2; sleep 8
for i in $(seq 1 24); do [ "$(ls -A /sys/class/kfd/kfd/proc 2>/dev/null | wc -l)" = 0 ] && break; sleep 5; done
exec 9>"$LOCK"; flock -n 9 || { log "ABORT: GPU lock held"; exit 3; }
docker rm -f "$NAME" >/dev/null 2>&1
# NCPUMOE=auto (default): let llama.cpp common_fit_params place layers/experts to fit free VRAM (an explicit -ngl disables it)
if [ "${NCPUMOE:-auto}" = auto ]; then PLACE="${FIT_ARGS:-}"; else PLACE="-ngl 999 --n-cpu-moe $NCPUMOE"; fi
log "[win] starting llama-server NCPUMOE=${NCPUMOE:-20} CTX=${CTX:-36864} model=$SHARD1"
docker run -d --name "$NAME" --device /dev/kfd --device /dev/dri --group-add video --ipc host --security-opt seccomp=unconfined \
  -e HSA_OVERRIDE_GFX_VERSION=10.3.0 -e GGML_HIP_TOPK_LARGE=1 \
  -v "$GGUFDIR":/models:ro -v ${ENGRAM_DIR:-/mnt/llm-models/DeepSeek-V4.1-Flash-1017-GSQ-RCO}:${ENGRAM_DIR:-/mnt/llm-models/DeepSeek-V4.1-Flash-1017-GSQ-RCO}:ro -p 127.0.0.1:$PORT:8080 \
  --entrypoint /opt/llama.cpp/build/bin/llama-server "$IMG" \
  -m /models/$SHARD1 --alias dsv41-iq2xs --host 0.0.0.0 --port 8080 \
  -c ${CTX:-36864} --parallel 4 $PLACE --lazy-mode auto -fa on \
  -ctk q8_0 -ctv q8_0 -b 512 -ub 256 --spec-type none --jinja --reasoning-format deepseek --no-warmup ${LLAMA_EXTRA:-} >/dev/null \
  || { log "ABORT: docker run failed"; exit 4; }
ok=0
for i in $(seq 1 ${BOOT_ITERS:-240}); do
  curl -fsS -m3 http://127.0.0.1:$PORT/health 2>/dev/null | grep -q ok && { ok=1; break; }
  docker ps --filter name=$NAME --format '{{.Names}}' | grep -q $NAME || { log "[win] container exited during load"; docker logs $NAME 2>&1 | tail -30 | tee -a $WLOG; exit 4; }
  avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); [ "$avail" -lt 10 ] && { log "[win] MemAvailable $avail GiB < 10 - ABORT"; exit 4; }
  [ $((i % 12)) = 0 ] && log "[win] loading... $((i*10))s; $(docker logs $NAME 2>&1 | tail -1 | cut -c1-160)"
  sleep 10
done
[ $ok = 1 ] || { log "[win] health timeout"; docker logs $NAME 2>&1 | tail -40 | tee -a $WLOG; exit 4; }
log "[win] HEALTHY after $((i*10))s"; docker logs $NAME 2>&1 | grep -iE 'offload|CPU_Mapped|ROCm[0-9] model buffer|KV' | head -20 | tee -a $WLOG
# smoke: one chat + timing
curl -s -m 900 http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"dsv41-iq2xs","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"temperature":0,"max_tokens":512}' \
  > $OUT/smoke.json; log "[win] smoke: $(python3 -c "import json;d=json.load(open('$OUT/smoke.json'));print(repr(d['choices'][0]['message']['content'][:200]), d.get('timings',{}).get('predicted_per_second'))" 2>&1)"
[ -n "${PROBE:-}" ] && { log "[win] probe"; timeout ${PROBE_TIMEOUT:-3600} python3 -I $Q/recall_probe.py http://127.0.0.1:$PORT/v1 dsv41-iq2xs $OUT/probe.json ${PROBE_SIZES:-40 200 800} 2>&1 | tail -30 | tee -a $WLOG; }
[ "${SMOKE:-0}" = 1 ] && { log "[win] SMOKE done"; exit 0; }
log "[win] quality eval $LABEL"
bash $Q/run_quality.sh $LABEL http://127.0.0.1:$PORT/v1 dsv41-iq2xs 2>&1 | tail -80 | tee -a $WLOG
log "[win] done"
