"""FT35 OOM repro: one ~211K-token prompt (prefix_ab 75000 words, A1 only is enough) then c4 decode. usage: BASE OUT"""
import json, os, subprocess, sys
B, OUT = sys.argv[1], sys.argv[2]
F = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, F + '/C1-step5')
env = dict(os.environ, PREFIX_SIZES='75000')
rc = subprocess.run([sys.executable, '-I', F + '/prefix_ab.py', B, OUT + '.prefix.json', F + '/prefix-ref-prod.json'], env=env).returncode
from c4_check import run_c4  # noqa
d = {'prefix_rc': rc}
try:
    d['c4'] = round(run_c4(B)['c4'], 2)
except Exception as e:
    d['c4_error'] = repr(e)[:300]
json.dump(d, open(OUT, 'w'), indent=1); print('FT35', d, flush=True)
sys.exit(0 if 'c4' in d else 1)
