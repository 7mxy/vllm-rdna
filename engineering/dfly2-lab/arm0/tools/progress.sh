L=/opt/deepseek-v41/kernels/kp_v41/arm0/out/latest/window.log
S=/opt/deepseek-v41/kernels/kp_v41/arm0/out/serve.log
last=$(wc -l < $L); seen=""
while true; do
  n=$(wc -l < $L)
  if [ "$n" -gt "$last" ]; then sed -n "$((last+1)),${n}p" $L | grep -E "HEALTHY|DETERMINISM|C1|PREFILL|C4|PROFILED|did not reach|ABORT|exited|ALERT|restore\]|MemAvailable|init failed" | cut -c1-300; last=$n; fi
  for pat in "GpuExchange up" "selfcheck #1 shape" "MISMATCH" "split 40 layers" "Model loading took" "out of memory" "LLVM ERROR" "Error"; do
    case "$seen" in *"|$pat|"*) continue;; esac
    if grep -aq "$pat" $S 2>/dev/null; then grep -a "$pat" $S | grep -v amdsmi | head -1 | cut -c1-220; seen="$seen|$pat|"; fi
  done
  grep -q "prod C2 healthy\|ALERT" $L && break
  sleep 20
done
