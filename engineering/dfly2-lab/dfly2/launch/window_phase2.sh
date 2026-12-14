#!/bin/bash
# Run only after explicit authorization to stop and restore production.
set -euo pipefail
L=/opt/deepseek-v41/lab/dfly2/launch
K=/opt/deepseek-v41/kernels/kp_v41
F=/opt/deepseek-v41/ar-opt/finetune
if [[ $# != 5 || "$1" != --authorized-production-outage ]]; then
  printf 'Usage after explicit approval: %s --authorized-production-outage ARM MAXLEN DIAGNOSTIC PREFLIGHT_SHA256\n' "$0" >&2
  exit 2
fi
arm=$2 maxlen=$3 diagnostic=$4 stamp=$5
args=("$arm" --maxlen "$maxlen")
case "$diagnostic" in
  0) driver="$F/window_driver.py" ;;
  1) driver="$L/driver_replay.py"; args+=(--diagnostic) ;;
  2) driver="$F/window_driver.py"; args+=(--iterprof) ;;
  *) exit 2 ;;
esac
/usr/bin/python3 -IB "$L/phase2.py" "${args[@]}" --verify "$stamp"
cd "$K"
# No KEEP_PROD_DOWN, PROD_ALREADY_DOWN, profiling override, or inherited
# config knobs. A new run must recheck parity; the harness always restores.
exec /usr/bin/env -i PATH=/usr/bin:/bin HOME=/opt/deepseek-v41/host USER=m LANG=C.UTF-8 \
  XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:?}" DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}" \
  ARM="phase2-$arm" SERVE=../../../dfly2/gitea-lab/dfly2/launch/serve_phase2.sh \
  DFLY2_PHASE2_ARM="$arm" DFLY2_PHASE2_MAXLEN="$maxlen" DFLY2_PHASE2_DIAGNOSTIC="$diagnostic" DFLY2_PHASE2_PREFLIGHT="$stamp" \
  MIN_AVAIL_GB=4 BOOT_ITERS=120 PROD_RESTORE_WAIT=3600 CORRECTNESS_TIMEOUT=1500 \
  CORRECTNESS_DRIVER="$driver" PREFIX_EXPECT=on C1_REPEAT=1 \
  /bin/bash arm0/window_tune.sh
