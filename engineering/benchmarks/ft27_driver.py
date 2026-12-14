"""FT27 driver: Codex's window_driver.py (parity, frozen texts, long logprobs, prefill, c1, c2, KV) then the c4 coding check.
usage: ft27_driver.py BASE OUT (env as window_driver)"""
import json, os, subprocess, sys
B, OUT = sys.argv[1], sys.argv[2]
F = os.path.dirname(os.path.abspath(__file__))
r = subprocess.run([sys.executable, '-I', F + '/window_driver.py', B, OUT], env=os.environ)
sys.path.insert(0, F + '/C1-step5')
from c4_check import run_c4
c4 = run_c4(B)
d = json.load(open(OUT)) if os.path.exists(OUT) else {}
d['c4'] = round(c4['c4'], 2); d['c4_cases'] = [round(c['aggregate_tok_s'], 2) for c in c4['cases']]
json.dump(d, open(OUT, 'w'), indent=1); print('C4', d['c4'], d['c4_cases'], flush=True)
sys.exit(r.returncode)
