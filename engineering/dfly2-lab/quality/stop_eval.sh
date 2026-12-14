#!/usr/bin/env bash
# Stop a running run_quality.sh (and its inspect children) so the enclosing window proceeds to restore prod.
# Only touches processes whose args contain run_quality.sh or 'inspect eval'; never VLLM/prod PIDs.
for p in $(ps -eo pid,args | awk '/run_quality\.sh/ && !/awk/ {print $1}'); do pkill -TERM -P $p 2>/dev/null; kill -TERM $p 2>/dev/null; done
sleep 5
for p in $(ps -eo pid,args | awk '/inspect eval/ && !/awk/ {print $1}'); do kill -TERM $p 2>/dev/null; done
echo "stop_eval: sent TERM $(date -u +%T)"
