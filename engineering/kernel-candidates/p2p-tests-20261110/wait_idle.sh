#!/usr/bin/env bash
# Wait until: time >= NOT_BEFORE (UTC epoch), and for IDLE_S continuous seconds: no dsv4-j11-window unit active,
# no KFD process outside the dsv4-c2 tree, C2 /health 200. Exit 0 when met (CPU only; touches nothing).
NOT_BEFORE=${NOT_BEFORE:-$(date -u -d '17:55' +%s)}; IDLE_S=${IDLE_S:-600}; since=0
while true; do
  now=$(date +%s); ok=1
  [ "$now" -lt "$NOT_BEFORE" ] && ok=0
  systemctl --user list-units 'dsv4-j11-window@*' --no-legend --state=activating,active | grep -q . && ok=0
  curl -s -o /dev/null -w '%{http_code}' --max-time 5 http://127.0.0.1:18320/health | grep -q 200 || ok=0
  if [ $ok = 1 ]; then
    c2=$(systemctl --user show -p MainPID --value dsv4-c2); tree=" $c2 $(pstree -p "$c2" 2>/dev/null | grep -oE '\([0-9]+\)' | tr -d '()' | tr '\n' ' ') "
    for p in $(ls /sys/class/kfd/kfd/proc/); do case "$tree" in *" $p "*) ;; *) ok=0;; esac; done
    # lock holders must all be in the C2 tree (C2's flock)
    for p in $(lslocks -n -o PID,PATH 2>/dev/null | awk '/dsv4-v620-performance.lock/{print $1}'); do case "$tree" in *" $p "*) ;; *) ok=0;; esac; done
  fi
  if [ $ok = 1 ]; then [ $since = 0 ] && since=$now; [ $((now - since)) -ge $IDLE_S ] && { date -u; echo IDLE_OK; exit 0; }
  else since=0; fi
  sleep 20
done
