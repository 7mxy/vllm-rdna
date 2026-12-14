#!/bin/bash
# Kernel 7.0 P2P trial runner. C2 does not start on 7.x (unit pre-check), so the guarded window units (which require a
# healthy C2) cannot be used; this calls the same exclusive runner directly.  Usage: run_k7.sh j16k7a|j16k7b
# j16k7a = 2-minute eviction reproducer (p2p/kp_p2p_evict.py);  j16k7b = full model, P2P on, probe, natural+tf+perf.
set -u
REV="${1:?revision}"
ROOT=/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-recovery-20261027
H=$ROOT/fast-correct-dspark-20261104
case "$(uname -r)" in 7.*) ;; *) echo "refusing: kernel $(uname -r) is not 7.x (use the window units on 6.8)"; exit 2;; esac
systemctl --user is-active --quiet dsv4-c2.service && { echo "refusing: C2 active"; exit 2; }
[ -z "$(ls -A /sys/class/kfd/kfd/proc)" ] || { echo "refusing: KFD clients present: $(ls /sys/class/kfd/kfd/proc)"; exit 2; }
fuser /tmp/dsv4-v620-performance.lock >/dev/null 2>&1 && { echo "refusing: GPU lock held"; exit 2; }
cd "$ROOT" || exit 2
export B43_RUN_REVISION="$REV"
LOG=/opt/deepseek-v41/kernels/k7/runner-$REV-$(date -u +%H%M%S).log
/opt/deepseek-v41/venv/bin/python -B runner.py "$H/queue-boundary43-cold-$REV.json" --execute > "$LOG" 2>&1
echo "runner exit=$? log=$LOG"; tail -5 "$LOG" | cut -c1-400
journalctl -k --no-pager --since '-20min' | grep -iE 'amdgpu|kfd' | tail -15 | cut -c1-220
