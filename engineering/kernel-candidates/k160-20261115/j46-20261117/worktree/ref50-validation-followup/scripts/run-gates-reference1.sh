#!/usr/bin/env bash
# Ref50 validation gate runner. Runs Gates B (PPL), C (short concurrency) and
# D (59K concurrent retrieval) against the running server on :18320, saving all
# evidence into this validation directory. Read-only with respect to the source
# tree and the original checkpoint artifacts.
set -uo pipefail

V=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TREE=/opt/deepseek-v41/archive/framework-src/vllm-rdna-v031
PY="$TREE/.venv/bin/python"
BASE=http://127.0.0.1:18320
URL=$BASE/v1/completions
MODEL=dsv4-flash

echo "=== waiting for server health on :18320 ==="
for i in $(seq 1 120); do
    if curl -s -o /dev/null -w '%{http_code}' "$BASE/health" 2>/dev/null | grep -q 200; then
        echo "server healthy after ${i}x5s"; break
    fi
    sleep 5
done

echo ""
echo "=== GATE B: PPL probe ==="
"$PY" "$TREE/tools/rdna/port_v031/ppl_probe.py" --url "$URL" --model "$MODEL" \
    | tee "$V/ref50-validate-ppl.txt"; PPL_RC=${PIPESTATUS[0]}

echo ""
echo "=== GATE C: short concurrency probe (2 repeats) ==="
for r in 1 2; do
    if [[ $r -eq 1 ]]; then OUT="$V/ref50-validate-concurrency-probe.txt"; else OUT="$V/ref50-validate-concurrency-probe-repeat2.txt"; fi
    echo "--- repeat $r ---"
    "$PY" "$TREE/tools/rdna/port_v031/concurrency_probe.py" --url "$URL" --model "$MODEL" \
        | tee "$OUT"; CONC_RC=${PIPESTATUS[0]}
done

echo ""
echo "=== GATE D: 59K concurrent retrieval (c=2, indices 0,1, max-tokens 64) ==="
"$PY" /opt/deepseek-v41/historical-projects/deepseek-v4-v620-llamacpp/scripts/bench-vllm-ref36-long-concurrency.py \
    --base-url "$BASE" --model "$MODEL" --indices 0,1 --max-tokens 64 --target-tokens 59000 \
    | tee "$V/ref50-validate-c2-59k-64out.json"; RET_RC=${PIPESTATUS[0]}

echo ""
echo "=== SUMMARY ==="
echo "PPL rc=$PPL_RC ; concurrency rc=$CONC_RC ; retrieval rc=$RET_RC"
echo "(retrieval rc 0 == all_recovered true)"
