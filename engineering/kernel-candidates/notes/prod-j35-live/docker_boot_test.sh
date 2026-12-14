#!/usr/bin/env bash
# GPU boot test of the J35 Portainer stack: stop systemd prod, run the stack via docker compose, exact-diff on :18320,
# tear down, ALWAYS restore systemd prod (reset-failed first: start-limit bit us on 2026-11-14).
set -u
KP=/opt/deepseek-v41/kernels; OUT=$KP/notes/prod-j35-live
YML=/opt/deepseek-v41/historical-projects/deepseek-v4-v620-llamacpp/deploy/portainer-dsv4-flash-vllm-c2.yml
VENV=/opt/deepseek-v41/venv/bin/python
log(){ echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/docker-boot-test.log"; }
health(){ curl -s -m3 -o /dev/null -w '%{http_code}' http://127.0.0.1:18320/health 2>/dev/null | grep -q 200; }
restore(){
  log "[restore] compose down"
  docker compose -p dsv4-c2-j35-test -f "$YML" down -t 90 >>"$OUT/docker-boot-test.log" 2>&1
  for i in $(seq 1 24); do [ -z "$(ls -A /sys/class/kfd/kfd/proc 2>/dev/null)" ] && break; sleep 5; done
  local deadline=$((SECONDS+600))
  while :; do
    health && systemctl --user is-active -q dsv4-c2 && { log "[restore] systemd prod healthy (200)"; return 0; }
    systemctl --user reset-failed dsv4-c2 2>/dev/null
    systemctl --user is-active -q dsv4-c2 || systemctl --user is-activating -q dsv4-c2 2>/dev/null || systemctl --user start --no-block dsv4-c2
    sleep 15
    [ "$SECONDS" -ge "$deadline" ] && { log "[restore] PROD STILL DOWN after 600s — ALERT"; return 2; }
  done
}
trap restore EXIT
log "[test] stopping systemd prod"
systemctl --user stop dsv4-c2; sleep 8
for i in $(seq 1 24); do [ -z "$(ls -A /sys/class/kfd/kfd/proc 2>/dev/null)" ] && break; sleep 5; done
log "[test] compose up"
docker compose -p dsv4-c2-j35-test -f "$YML" up -d >>"$OUT/docker-boot-test.log" 2>&1 || { log "[test] compose up FAILED"; exit 1; }
ok=0; for i in $(seq 1 90); do health && { ok=1; break; }; docker ps --format '{{.Names}}' | grep -q '^dsv4-flash-c2$' || { log "[test] container exited"; break; }; sleep 10; done
docker logs --tail 40 dsv4-flash-c2 > "$OUT/docker-container-tail.log" 2>&1
if [ "$ok" = 1 ]; then
  log "[test] container healthy; exact-diff"
  ARM_OUT="$OUT" "$VENV" -B $KP/tools/exact_diff_probe.py http://127.0.0.1:18320 2>&1 | tee -a "$OUT/docker-boot-test.log"
  curl -s -m5 http://127.0.0.1:18320/v1/models | tee -a "$OUT/docker-boot-test.log"; echo >> "$OUT/docker-boot-test.log"
  docker exec dsv4-flash-c2 sh -c 'ls -la /dev/shm/kp-a2a-c2-j35-shardq' 2>&1 | tee -a "$OUT/docker-boot-test.log"
  docker logs dsv4-flash-c2 2>&1 | grep "dsv4-c2:" | tee -a "$OUT/docker-boot-test.log"
  log "[test] DONE ok"
else
  log "[test] container did NOT reach health"; tail -15 "$OUT/docker-container-tail.log" | tee -a "$OUT/docker-boot-test.log"
fi
