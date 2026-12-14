#!/usr/bin/env bash
# DeepSeek-V4.1-Flash-1017 REAP192 on 4xV620, config "G4" (2026-11-20): exact reference config.
# c1 9.94 / c4 23.6 / 2K prefill 127 tok/s; deterministic; bit-identical to the K4 eager reference.
# Needs: GPU lock + prod C2 stopped (use window_tune.sh for guarded runs), TTM pages_limit 49807360 (ttm-pages-limit.service),
# Engram on NVMe (/opt/deepseek-v41/archive/dsv41-engram via the assembled model dir). Usage: PORT=18321 ./serve_v41_g4.sh
# Variants: DSPARK=1 -> D4 (c1 11.9, c4 22.4; not output-identical to non-spec).
set -u
A=$(cd "$(dirname "$0")" && pwd)
export AG_VIA_GRED=1 NO_EAGER=1 GEMV=1 MHC=1 GRED=1 OFFLOAD_GB=${OFFLOAD_GB:-40} OFFLOAD_PARAMS="w13_weight w2_weight" PINPOOL=1 \
       PINPOOL_GB=${PINPOOL_GB:-34} HOTCOLD=1 HOT_PER_LAYER=${HOT_PER_LAYER:-22} HOT_HIST=$A/hist-A
if [ "${DSPARK:-0}" = 1 ]; then
  export GEMV_LIB=/opt/deepseek-v41/kernels/kp_v41/gemv/build/g3/kp_gemv_g3.so GEMV_MAX_ROWS=16 OFFLOAD_GB=48 PINPOOL_GB=36 HOT_PER_LAYER=20
  export EXTRA_ARGS='--compilation-config {"cudagraph_mode":"PIECEWISE","cudagraph_capture_sizes":[1,2,4,8,12,16]} --speculative-config {"method":"dspark","num_speculative_tokens":3}'
else
  export EXTRA_ARGS='--compilation-config {"cudagraph_mode":"PIECEWISE","cudagraph_capture_sizes":[1,2,4]}'
fi
exec bash $A/serve_v41_tune.sh
