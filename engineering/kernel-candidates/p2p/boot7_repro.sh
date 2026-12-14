#!/usr/bin/env bash
# Run the standalone P2P eviction reproducer on the 7.0 kernel under the campaign GPU lock.
# Same env as the 6.8 control arm j16kq3; new output dir so the 6.8 evidence is preserved.
# Expected discriminating result on 7.0: p2p_on fork/pageable_copy phases no longer show the
# ~77% evicted / ~7 evictions-per-second storm that the 6.8 control shows.
set -uo pipefail

OUT=/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-recovery-20261027/fast-correct-dspark-20261104/retrieval-j16kq9
if [ -e "$OUT" ]; then echo "refusing to overwrite existing $OUT"; exit 1; fi
mkdir -p "$OUT"

LOCK=/tmp/dsv4-v620-performance.lock
# C2 is stopped on 7.0, so the lock is free; take it non-blocking and fail loudly if someone else owns it.
exec 9>"$LOCK"
flock -n 9 || { echo "GPU lock held by another process; not running"; exit 75; }

cd /opt/deepseek-v41/kernels/p2p || exit 1

env \
  ARM_OUT="$OUT" \
  KP_ITERS="${KP_ITERS:-30}" \
  KP_SUBRUN_S="${KP_SUBRUN_S:-260}" \
  LD_LIBRARY_PATH=/opt/deepseek-v41/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib:/opt/deepseek-v41/venv/lib/python3.12/site-packages/_rocm_sdk_libraries/lib:/opt/deepseek-v41/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib:/opt/deepseek-v41/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib/host-math/lib:/opt/deepseek-v41/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib/rocm_sysdeps/lib:/opt/deepseek-v41/venv/lib/python3.12/site-packages/torch/lib \
  ROCM_HOME=/opt/deepseek-v41/venv/lib/python3.12/site-packages/_rocm_sdk_devel \
  ROCM_PATH=/opt/deepseek-v41/venv/lib/python3.12/site-packages/_rocm_sdk_devel \
  HIP_PATH=/opt/deepseek-v41/venv/lib/python3.12/site-packages/_rocm_sdk_devel \
  HIP_ROOT_DIR=/opt/deepseek-v41/venv/lib/python3.12/site-packages/_rocm_sdk_devel \
  ROCM_SDK_ROOT=/opt/deepseek-v41/venv/lib/python3.12/site-packages/_rocm_sdk_devel \
  HIP_VISIBLE_DEVICES=0,1,2,3 \
  HSA_FORCE_FINE_GRAIN_PCIE=1 \
  GPU_MAX_HW_QUEUES=2 \
  OMP_NUM_THREADS=4 \
  PYTHONFAULTHANDLER=1 \
  PYTHONDONTWRITEBYTECODE=1 \
  /opt/deepseek-v41/venv/bin/python -B kp_p2p_evict.py

echo "--- summary ---"
python3 - "$OUT" <<'PY'
import json, sys
d = json.load(open(sys.argv[1] + '/kp-p2p-evict.json'))
for label, v in d.items():
    r = v['ranks'][0]
    print(label, 'exit', v['exitcodes'])
    for p in r.get('phases', []):
        print('   %-16s evicted=%5s%%  reduce_med=%8s ms  smi=%s' % (p['phase'], p['evicted_pct'], p['reduce_ms_median'], p['smi']))
PY
