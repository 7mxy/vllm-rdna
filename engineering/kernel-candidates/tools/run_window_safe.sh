#!/usr/bin/env bash
# Safe guarded-window runner: starts dsv4-j11-window@<rev>, enforces a hard wall timeout, force-frees the GPU lock on hang,
# and ALWAYS verifies/restores prod C2 afterward. Usage: run_window_safe.sh <rev> <max_seconds>
set -u
REV="$1"; MAXS="${2:-2400}"
WIN="dsv4-j11-window@${REV}.service"
echo "[safe] starting $WIN (max ${MAXS}s)"
systemctl --user start --no-block "$WIN"
START=$(date +%s)
while :; do
  S=$(systemctl --user is-active "$WIN" 2>/dev/null)
  [ "$S" != "activating" ] && [ "$S" != "active" ] && { echo "[safe] window ended: $S"; break; }
  NOW=$(date +%s); EL=$((NOW-START))
  if [ "$EL" -ge "$MAXS" ]; then
    echo "[safe] TIMEOUT ${EL}s -> force-stopping window + freeing lock"
    systemctl --user stop "$WIN" 2>/dev/null
    sleep 2
    # kill any lingering window server/engine on the window port 18321 (NOT prod 18320)
    for p in $(pgrep -f 'port 18321' 2>/dev/null); do kill "$p" 2>/dev/null; done
    sleep 2
    for p in $(pgrep -f 'port 18321' 2>/dev/null); do kill -9 "$p" 2>/dev/null; done
    break
  fi
  sleep 15
done
# ALWAYS restore prod C2 and verify health
echo "[safe] ensuring prod C2 healthy"
if ! curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:18320/health 2>/dev/null | grep -q 200; then
  systemctl --user reset-failed dsv4-c2 2>/dev/null
  systemctl --user start --no-block dsv4-c2
fi
DEAD=$((SECONDS+360))
until curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:18320/health 2>/dev/null | grep -q 200; do
  sleep 10
  [ "$SECONDS" -ge "$DEAD" ] && { echo "[safe] PROD STILL DOWN after restore attempt — ALERT"; exit 2; }
  systemctl --user is-failed -q dsv4-c2 && { systemctl --user reset-failed dsv4-c2; systemctl --user start --no-block dsv4-c2; }
done
echo "[safe] prod C2 healthy (health 200)"
