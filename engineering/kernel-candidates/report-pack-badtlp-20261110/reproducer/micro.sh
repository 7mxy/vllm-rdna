#!/usr/bin/env bash
# micro.sh <label> <out>: one sub-run of p2p/kp_p2p_evict.py (KP_LABELS) under the campaign GPU lock (C2 must be stopped).
set -uo pipefail
LABEL=$1; OUT=$(realpath -m "$2")
[ -e "$OUT/evict-$LABEL" ] && { echo "refusing to overwrite $OUT/evict-$LABEL"; exit 1; }
mkdir -p "$OUT"
exec 9>/tmp/dsv4-v620-performance.lock
flock -n 9 || { echo "GPU lock held; not running"; exit 75; }
[ -n "$(ls /sys/class/kfd/kfd/proc 2>/dev/null)" ] && { echo "KFD processes present: $(ls /sys/class/kfd/kfd/proc)"; exit 76; }
journalctl -k -f -n 0 -o short-iso --no-pager > "$OUT/kernel-$LABEL.log" 2>&1 & KJ=$!
V=/opt/deepseek-v41/venv/lib/python3.12/site-packages
cd /opt/deepseek-v41/kernels/p2p || exit 1
env ARM_OUT="$OUT" KP_LABELS="$LABEL" KP_ITERS="${KP_ITERS:-30}" KP_SUBRUN_S="${KP_SUBRUN_S:-260}" \
  LD_LIBRARY_PATH=$V/_rocm_sdk_core/lib:$V/_rocm_sdk_libraries/lib:$V/_rocm_sdk_devel/lib:$V/_rocm_sdk_devel/lib/host-math/lib:$V/_rocm_sdk_devel/lib/rocm_sysdeps/lib:$V/torch/lib \
  ROCM_HOME=$V/_rocm_sdk_devel ROCM_PATH=$V/_rocm_sdk_devel HIP_PATH=$V/_rocm_sdk_devel HIP_ROOT_DIR=$V/_rocm_sdk_devel ROCM_SDK_ROOT=$V/_rocm_sdk_devel \
  HIP_VISIBLE_DEVICES=0,1,2,3 HSA_FORCE_FINE_GRAIN_PCIE=1 GPU_MAX_HW_QUEUES=2 OMP_NUM_THREADS=4 PYTHONFAULTHANDLER=1 PYTHONDONTWRITEBYTECODE=1 \
  /opt/deepseek-v41/venv/bin/python -B kp_p2p_evict.py
sleep 2; kill $KJ
cp "$OUT/kp-p2p-evict.json" "$OUT/kp-p2p-evict-$LABEL.json"
python3 - "$OUT/kp-p2p-evict-$LABEL.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
for label, v in d.items():
    print(label, 'exit', v['exitcodes'])
    for r in v['ranks']:
        print(' rank', r.get('rank'), r.get('error', ''))
        for p in r.get('phases', []):
            print('   %-16s evicted=%5s%%  reduce_med=%8s ms  smi=%s' % (p['phase'], p['evicted_pct'], p['reduce_ms_median'], p['smi']))
PY
