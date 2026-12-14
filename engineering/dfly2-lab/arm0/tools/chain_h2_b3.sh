#!/usr/bin/env bash
cd /opt/deepseek-v41/kernels/kp_v41/arm0
EA='--compilation-config {"cudagraph_mode":"PIECEWISE","cudagraph_capture_sizes":[1,2,4]}'
until curl -s -m3 -o /dev/null -w '%{http_code}' localhost:18320/health | grep -q 200; do sleep 15; done
env ARM=H2-iq2xs-hist IQ_HIST=/opt/deepseek-v41/kernels/kp_v41/arm0/hist-iq1 EVAL_LABEL=iq2xs-hist-collect2 TASKS="inspect_evals/gpqa_diamond --limit 8 --epochs 1|inspect_evals/mgsm -T limit_samples_per_lang=1|inspect_evals/humaneval --limit 8" TASK_TIMEOUT=3600 SERVE=serve_v41_iq.sh NO_EAGER=1 AG_VIA_GRED=1 GEMV=1 MHC=1 GRED=1 OFFLOAD_GB=0 HOTCOLD=0 MAXLEN=16384 BOOT_ITERS=540 IQ_SELFCHECK=0 EXTRA_ARGS="$EA" bash ./window_tune.sh > out/h2-window.log 2>&1
ls /opt/deepseek-v41/kernels/kp_v41/arm0/hist-iq1/*.json >/dev/null 2>&1 || { echo "NO HIST"; exit 1; }
sleep 60; until curl -s -m3 -o /dev/null -w '%{http_code}' localhost:18320/health | grep -q 200; do sleep 15; done
env ARM=B3-iq2xs-hot53 PROBE=1 PROBE_SIZES="200" IQ_HOT_HIST=/opt/deepseek-v41/kernels/kp_v41/arm0/hist-iq1 IQ_HOT=53 PINPOOL_GB=24 SERVE=serve_v41_iq.sh NO_EAGER=1 AG_VIA_GRED=1 GEMV=1 MHC=1 GRED=1 OFFLOAD_GB=0 HOTCOLD=0 MAXLEN=16384 BOOT_ITERS=540 IQ_SELFCHECK=0 EXTRA_ARGS="$EA" bash ./window_tune.sh > out/b3-window.log 2>&1
echo CHAIN DONE
