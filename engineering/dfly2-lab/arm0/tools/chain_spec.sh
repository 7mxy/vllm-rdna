#!/usr/bin/env bash
A=/opt/deepseek-v41/kernels/kp_v41/arm0; cd $A
for NST in 2 4; do
  W0=$(readlink -f out/latest); until grep -qE 'prod C2 healthy|PROD STILL DOWN' $W0/window.log; do sleep 15; done; sleep 60
  until curl -s -m3 -o /dev/null -w '%{http_code}' localhost:18320/health | grep -q 200; do sleep 15; done
  CAP=$([ $NST = 4 ] && echo '[1,2,4,8,12,16,20]' || echo '[1,2,4,8,12]')
  EA="--compilation-config {\"cudagraph_mode\":\"PIECEWISE\",\"cudagraph_capture_sizes\":$CAP} --speculative-config {\"method\":\"dspark\",\"num_speculative_tokens\":$NST}"
  env ARM=S$NST-dspark$NST ENGRAM_IQ4=/opt/deepseek-v41/model-storage/models/V41-engram-iq4nl/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf IQ_BALANCE=1 MNBT=1024 SPLITK_CAP=4294967296 IQ_HOT_HIST=$A/hist-iq1 IQ_HOT=45 PINPOOL_GB=45 GEMV_LIB=/opt/deepseek-v41/kernels/kp_v41/gemv/build/g3/kp_gemv_g3.so GEMV_MAX_ROWS=16 SERVE=serve_v41_iq.sh NO_EAGER=1 EXTRA_ARGS="$EA" AG_VIA_GRED=1 GEMV=1 MHC=1 GRED=1 OFFLOAD_GB=0 HOTCOLD=0 MAXLEN=16384 BOOT_ITERS=540 IQ_SELFCHECK=0 MIN_AVAIL_GB=8 bash ./window_tune.sh > out/s$NST-window.log 2>&1
  W=$(readlink -f out/latest); echo "== NST=$NST $W"; grep -E '^(C1|C2|C4|PREFILL|DET)|did not|ABORT' $W/window.log | cut -c1-160
done
echo SPEC DONE
