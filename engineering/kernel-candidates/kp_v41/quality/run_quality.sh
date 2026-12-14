#!/usr/bin/env bash
# Same-prompt quality comparison for V4.1 arms. Usage: run_quality.sh <label> <base_url_v1> <served_id>
# Tasks/limits/decoding identical for every arm (temperature 0, max_tokens 4096, 4 concurrent). Logs -> quality/<label>-<stamp>/
set -u
LABEL=$1; BASE=$2; MODEL=$3
B=/opt/deepseek-v41/archive/bench-public; Q=/opt/deepseek-v41/kernels/kp_v41/quality
OUT=$Q/$LABEL-$(date -u +%Y%m%dT%H%M%SZ); mkdir -p $OUT
source $B/venv/inspect/bin/activate
export OPENAI_API_KEY=local-dummy HF_HOME=/opt/deepseek-v41/archive/hf-cache XDG_CACHE_HOME=$B/cache TMPDIR=$B/cache/tmp BUILDX_BUILDER=default
mkdir -p $TMPDIR
# Tier: TIER=screen (default) = GPQA 10 + MGSM 1/lang (11) + HumanEval 10 (~30 samples, <1 h); TIER=full = 25 + 33 + 30.
# Screen items are the first N of the full set, so a full run extends a screen run. tier.env (optional) overrides for already-launched windows.
[ -f $Q/tier.env ] && source $Q/tier.env
if [ "${TIER:-screen}" = screen ]; then : ${GPQA_N:=10} ${MGSM_PER_LANG:=1} ${HE_N:=10}; fi
COMMON="--model openai/$MODEL --model-base-url $BASE --temperature 0 --max-tokens ${MAXTOK:-4096} --max-connections 4 --seed 7 -M responses_api=false -M client_timeout=7200 --max-retries 3 --no-fail-on-error --log-dir $OUT"
# responses_api=false: 2026-11-20 the default Responses API path did not cap generation at max_tokens on vLLM (runaway samples)
# client_timeout=7200: the OpenAI SDK default 600 s timeout silently retried every generation longer than 10 min (2026-11-20 root cause of the "stalls")
# TASKS (optional) = '|'-separated task specs that REPLACE the default set, e.g. TASKS="inspect_evals/cybermetric_80"
if [ -n "${TASKS:-}" ]; then IFS='|' read -ra SPECS <<< "$TASKS"; else SPECS=("inspect_evals/gpqa_diamond --limit ${GPQA_N:-25} --epochs 1" "inspect_evals/mgsm -T limit_samples_per_lang=${MGSM_PER_LANG:-3}" "inspect_evals/humaneval --limit ${HE_N:-30}"); fi
[ -n "${EXTRA_TASKS:-}" ] && SPECS+=("$EXTRA_TASKS")
for spec in "${SPECS[@]}"; do
  echo "== $(date -u +%T) $LABEL $spec" | tee -a $OUT/run.log
  timeout ${TASK_TIMEOUT:-5400} inspect eval $spec $COMMON 2>&1 | tail -25 | tee -a $OUT/run.log
done
echo "QUALITY DONE $LABEL $(date -u +%T)" | tee -a $OUT/run.log
