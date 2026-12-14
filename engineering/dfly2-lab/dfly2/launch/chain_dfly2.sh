#!/usr/bin/env bash
# DFLY2 probe GPU window (Claude, 2026-12-12). Waits until the tuning thread's FT chain is idle and prod :18320 is healthy,
# then runs ONE window via the standard arm0/window_tune.sh harness (stops prod, takes /tmp/dsv4-v620-performance.lock,
# boots the lab arm on :18321, runs window_dfly2.py, restores prod and checks health).
# Arm = exact prod cand3 env (cand3_lowram_sc4k_prefix.sh exports) with three changes needed for the dump:
#   --no-swa-bounded-replay (every layer on every prefill row), no prefix caching (prefill-only resend must recompute),
#   DFLY2_DUMP_DIR + /opt/deepseek-v41/dfly2-data/hook on PYTHONPATH (launch/serve_dfly2.sh). Prod files untouched.
set -uo pipefail
K=/opt/deepseek-v41/kernels/kp_v41; F=/opt/deepseek-v41/ar-opt/finetune; D=/opt/deepseek-v41/dfly2-data; R=/opt/deepseek-v41/rebase-evidence/RUNLOG.md
note(){ echo "- $(date -u +%H:%MZ) $*" >> $R; echo "$(date -u +%FT%TZ) $*" >> $D/logs/chain.log; }
busy(){ pgrep -f 'window_tune.sh|chain_ft[0-9]|until grep -q .FT[0-9]' >/dev/null; }
healthy(){ [ "$(curl -s -m3 -o /dev/null -w '%{http_code}' http://127.0.0.1:18320/health)" = 200 ]; }
wait_idle(){
  echo "$(date -u +%FT%TZ) waiting for FT chain idle + prod healthy" >> $D/logs/chain.log
  while :; do
    if ! busy && healthy; then sleep 180; if ! busy && healthy; then break; fi; fi
    sleep 60
  done
}
eval "$(grep '^export' $F/C1-step5/rollout-frozen-mhc4-wsm2/cand3_lowram_sc4k_prefix.sh)"
unset PORT
export EXTRA_ARGS='--no-enable-extensible-kv-cache --enable-auto-tool-choice --tool-call-parser deepseek_v41 --long-prefill-token-threshold 4096 --compilation-config {"cudagraph_mode":"PIECEWISE","cudagraph_capture_sizes":[1,2,4,8,12,16]} --speculative-config {"method":"dspark","num_speculative_tokens":3} --no-swa-bounded-replay'
export DFLY2_DUMP_DIR=$D/dump DFLY2_RESULT=$D/window-results.json
mkdir -p $D/state $D/dump
cd $K
for attempt in 1 2 3 4 5 6; do
  wait_idle
  [ $attempt = 1 ] && note "DFLY2-probe start (lab arm :18321 = prod cand3 env + --no-swa-bounded-replay, no prefix cache, DFLY2_DUMP_DIR hook; W1 16 prompts + 2 long gen with DSpark k3, W2 prefill-only dump)"
  ARM=DFLY2-probe SERVE=../../../dfly2/launch/serve_dfly2.sh MIN_AVAIL_GB=4 BOOT_ITERS=360 PROD_RESTORE_WAIT=3600 \
    CORRECTNESS_DRIVER=$D/scripts/window_dfly2.py CORRECTNESS_TIMEOUT=2700 V41_OWNER_STATE_DIR=$D/state \
    bash arm0/window_tune.sh >> $D/logs/window.log 2>&1
  rc=$?
  [ $rc = 5 ] || break
  echo "$(date -u +%FT%TZ) window refused (rc 5: prod busy / other owner); retry in 10 min" >> $D/logs/chain.log; sleep 600
done
out=$(cat $D/state/out-dir 2>/dev/null)
note "DFLY2-probe exit $rc ($out); samples $(python3 -c "import json;r=json.load(open('$D/window-results.json'));print(len(r['samples']), sum(1 for s in r['samples'] if s.get('dump_files')))" 2>&1); prod health $(curl -s -m3 -o /dev/null -w '%{http_code}' http://127.0.0.1:18320/health)"
cp -f $out/serve-arm.log $D/logs/serve-arm.log 2>/dev/null; cp -f $out/correctness.json $D/logs/window-correctness.json 2>/dev/null
echo "DFLY2 WINDOW DONE rc=$rc" >> $D/logs/chain.log
