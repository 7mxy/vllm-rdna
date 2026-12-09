#!/bin/bash
# cand3 ExecStartPre: remove stale V4.1 shared segments that no process holds open (left by a crashed run),
# then require >= 110 GiB free /dev/shm for the 4 x 24.5 GiB expert pools.
shopt -s nullglob
for f in /dev/shm/kp-v41-epool-* /dev/shm/kp-v41-xchg-* /dev/shm/kp-v41-dmaar-* /dev/shm/kp-v41-gred-*; do
  case "$f" in /dev/shm/kp-v41-*) ;; *) continue ;; esac
  /usr/bin/fuser -s "$f" || /bin/rm -f -- "$f"
done
avail=$(df --output=avail -B1G /dev/shm | tail -1)
if [ "$avail" -lt 110 ]; then echo "only ${avail} GiB free in /dev/shm (need 110)"; exit 1; fi
