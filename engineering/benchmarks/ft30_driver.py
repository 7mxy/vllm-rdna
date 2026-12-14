"""FT30 driver (prod candidate): prefix_ab vs same-boot cache-off prod ref, tool gate, Codex window_driver (frozen texts, parity,
long logprobs, prefill, c1, c2, KV) and c4. usage: BASE OUT"""
import json, os, subprocess, sys
B, OUT = sys.argv[1], sys.argv[2]
F = os.path.dirname(os.path.abspath(__file__))
rc = {}
rc['prefix'] = subprocess.run([sys.executable, '-I', F + '/prefix_ab.py', B, OUT + '.prefix.json', F + '/prefix-ref-prod.json']).returncode
t = subprocess.run([sys.executable, '-I', '/opt/deepseek-v41/kernels/tools/tool_call_gate.py', B, OUT + '.tools.json'], capture_output=True, text=True)
print(t.stdout[-300:], flush=True); rc['tools'] = t.returncode
rc['window'] = subprocess.run([sys.executable, '-I', F + '/window_driver.py', B, OUT], env=os.environ).returncode
sys.path.insert(0, F + '/C1-step5')
from c4_check import run_c4
c4 = run_c4(B)
d = json.load(open(OUT)) if os.path.exists(OUT) else {}
d['c4'] = round(c4['c4'], 2); d['rc'] = rc
json.dump(d, open(OUT, 'w'), indent=1); print('C4', d['c4'], 'RC', rc, flush=True)
sys.exit(1 if any(rc.values()) else 0)
