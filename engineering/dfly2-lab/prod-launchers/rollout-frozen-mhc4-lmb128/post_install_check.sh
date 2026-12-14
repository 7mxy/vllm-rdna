#!/bin/bash
D=/opt/deepseek-v41/ar-opt/finetune/C1-step5/rollout-frozen-mhc4-lmb128; R=/opt/deepseek-v41/rebase-evidence/RUNLOG.md
until curl -s -m5 -o /dev/null -w '%{http_code}' http://127.0.0.1:18320/health | grep -q 200; do
  [ "$(systemctl --user show dsv4-c2 -p ActiveState --value)" = failed ] && { echo "- $(date -u +%H:%MZ) mhc4 prod FAILED to start" >> $R; exit 3; }; sleep 30; done
echo "- $(date -u +%H:%MZ) mhc4 prod healthy ($(tail -1 /opt/deepseek-v41/rebase-evidence/prod/logs/cand3.log); $(grep -h 'GPU KV cache size' /opt/deepseek-v41/kernels/kp_v41/arm0/out/serve.log | grep -v 'TP[123]' | tail -1 | sed 's/.*INFO //'))" >> $R
sleep 60
python3 -I /opt/deepseek-v41/kernels/tools/tool_call_gate.py http://127.0.0.1:18320 $D/tools.json > $D/tools.log 2>&1; trc=$?
cd /opt/deepseek-v41/ar-opt/finetune/C1-step5 && python3 -c "
import json,sys; sys.path.insert(0,'.'); from c4_check import run_c4
r=run_c4('http://127.0.0.1:18320'); json.dump(r,open('$D/c4-prod.json','w'),indent=1); print('C4', round(r['c4'],2))" > $D/c4-prod.log 2>&1
(cd /opt/deepseek-v41/rebase-evidence/moe-bench && timeout 1800 python3 -I decbal2_ab.py http://127.0.0.1:18320 $D/prod-after.json > $D/prod-after.log 2>&1)
echo "- $(date -u +%H:%MZ) mhc4 prod checks: tools rc $trc $(tail -1 $D/tools.log | cut -c1-200); $(grep -h 'C4\|MULTI' $D/c4-prod.log $D/prod-after.log | tr '\n' ' ')" >> $R
PREFIX_SIZES=1500,24000 python3 -I /opt/deepseek-v41/ar-opt/finetune/prefix_ab.py http://127.0.0.1:18320 $D/prefix-prod.json /opt/deepseek-v41/ar-opt/finetune/prefix-ref-prod.json > $D/prefix-prod.log 2>&1
echo "- $(date -u +%H:%MZ) mhc4 prod A/B: $(grep -h '"case"\|PREFIX_EXACT' $D/prefix-prod.log | python3 -c "
import sys,json
for l in sys.stdin:
  l=l.strip()
  if l.startswith('{'): d=json.loads(l); print(d['case'],d['ttft'],int(d['hit_tokens']),d['same_as_ref'],end='; ')
  else: print(l,end=' ')")" >> $R
echo DONE
