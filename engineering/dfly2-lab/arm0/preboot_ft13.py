"""PREBOOT_KERNEL_DRIVER for FT13: per-card bandwidth (one card at a time) + k25 act_round bitwise test. Usage: <out.json>"""
import json, subprocess, sys
OUT = sys.argv[1]; PY = sys.executable; A = '/opt/deepseek-v41/kernels/kp_v41'
res = {}
for name, cmd in (('percard', [PY, A + '/arm0/test_percard_bw.py', OUT + '.percard.json']),
                  ('act_round', [PY, A + '/iq2port/kern/test_act_round.py', OUT + '.actround.json'])):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600, cwd='/tmp')
    try:
        res[name] = json.load(open(cmd[-1]))
    except Exception as e:
        res[name] = dict(rc=p.returncode, err=(p.stderr or '')[-1500:], load_error=repr(e))
    print(name, p.returncode, (p.stdout or '')[-400:], flush=True)
res['pass'] = bool(res.get('act_round', {}).get('pass'))     # bandwidth is informational
json.dump(res, open(OUT, 'w'), indent=1)
sys.exit(0 if res['pass'] else 1)
