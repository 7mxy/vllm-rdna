#!/bin/bash
# Build vllm-rdna 0.34 (rdna_extras 9031c79) against ROCm 10.1 / torch 2.13 in a COPY of the 0.31 venv. Never touches prod venv.
set -euo pipefail
W=/opt/deepseek-v41/rebase-evidence
[ -d $W/venv ] || cp -a /opt/deepseek-v41/venv $W/venv
sed "s#/opt/deepseek-v41/venv#$W/venv#g; s#0.31.0+rdna.rocm101#0.34.0+rdna.rocm101#; s#JOBS=16#JOBS=8#g" /opt/deepseek-v41/build-history/rocm10/build-env.sh > $W/build-env-034.sh
. $W/build-env-034.sh
PY=$W/venv/bin/python
[ "$($PY -c "import sys;print(sys.prefix)")" = "$W/venv" ] || { echo "venv prefix wrong - abort"; exit 9; }
$PY -m pip uninstall -y vllm || true
cd $W/vllm-rdna
VLLM_USE_PRECOMPILED=0 ENABLE_CK=0 nice -n 10 $PY -m pip install -e . --no-build-isolation --no-deps -v
$PY -c 'import vllm, torch; print(vllm.__version__, torch.version.hip)'
