#!/usr/bin/env bash
A=/opt/deepseek-v41/kernels/kp_v41/arm0; cd $A
W0=$(readlink -f out/latest); until grep -qE 'prod C2 healthy|PROD STILL DOWN' $W0/window.log; do sleep 15; done; sleep 60
until curl -s -m3 -o /dev/null -w '%{http_code}' localhost:18320/health | grep -q 200; do sleep 15; done
EA='--compilation-config {"cudagraph_mode":"PIECEWISE","cudagraph_capture_sizes":[1,2,4,8,12,16]} --speculative-config {"method":"dspark","num_speculative_tokens":3}'
env ARM=P2-mnbt1024 MNBT=1024 SPLITK_CAP=4294967296 IQ_HOT_HIST=$A/hist-iq1 IQ_HOT=45 PINPOOL_GB=26 GEMV_LIB=/opt/deepseek-v41/kernels/kp_v41/gemv/build/g3/kp_gemv_g3.so GEMV_MAX_ROWS=16 SERVE=serve_v41_iq.sh NO_EAGER=1 EXTRA_ARGS="$EA" AG_VIA_GRED=1 GEMV=1 MHC=1 GRED=1 OFFLOAD_GB=0 HOTCOLD=0 MAXLEN=16384 BOOT_ITERS=540 IQ_SELFCHECK=0 PROBE=1 PROBE_SIZES="200" bash ./window_tune.sh > out/p2-window.log 2>&1
echo P2 DONE
