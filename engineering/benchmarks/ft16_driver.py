"""FT16 lab driver (CORRECTNESS_DRIVER): python -I ft16_driver.py <base> <out.json>
long-prompt exactness vs prod reference (LONG_REF), then prefill speed 8K / 32K. Read-only against the lab server."""
import json, os, re, subprocess, sys, time
B, OUTJ = sys.argv[1], sys.argv[2]
OUT = os.path.dirname(OUTJ)
T = '/opt/deepseek-v41/kernels/tools'
res = {'start': time.time()}
lo = os.environ.get('LONG_OUT', OUT + '/long.json')
r = subprocess.run(['python3', '-I', '/opt/deepseek-v41/ar-opt/finetune/long_probe.py', B, lo] + ([os.environ['LONG_REF']] if os.environ.get('LONG_REF') else []),
                   capture_output=True, text=True, timeout=3600)
res['long_rc'] = r.returncode; res['long_out'] = r.stdout[-1500:]; res['long_err'] = r.stderr[-800:]
print('[ft16] long rc=%d %s' % (r.returncode, r.stdout[-600:]), flush=True)
json.dump(res, open(OUTJ, 'w'), indent=1)
with open(OUT + '/speed.txt', 'a') as f:
    for n in (8000, 32000):
        subprocess.run(['python3', T + '/prefill_probe.py', B, str(n)], stdout=f, stderr=subprocess.STDOUT, timeout=1800, cwd='/tmp')
txt = open(OUT + '/speed.txt').read()
res['prefill'] = dict(zip(map(int, re.findall(r'"prompt_tokens": (\d+)', txt)), map(float, re.findall(r'"prefill_tok_s": ([0-9.]+)', txt))))
print('[ft16] prefill %s' % res['prefill'], flush=True)
json.dump(res, open(OUTJ, 'w'), indent=1)
sys.exit(0 if r.returncode == 0 else 7)
