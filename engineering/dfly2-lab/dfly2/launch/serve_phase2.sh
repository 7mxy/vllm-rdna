#!/bin/bash
# Entry point for the guarded arm harness only. CPU preflight calls phase2.py directly.
set -euo pipefail
args=("${DFLY2_PHASE2_ARM:?}" --maxlen "${DFLY2_PHASE2_MAXLEN:-34816}")
if [[ "${DFLY2_PHASE2_DIAGNOSTIC:-0}" == 1 ]]; then args+=(--diagnostic); fi
if [[ "${DFLY2_PHASE2_DIAGNOSTIC:-0}" == 2 ]]; then args+=(--iterprof); fi
exec /usr/bin/python3 -IB /opt/deepseek-v41/lab/dfly2/launch/phase2.py \
  "${args[@]}" --run "${DFLY2_PHASE2_PREFLIGHT:?}"
