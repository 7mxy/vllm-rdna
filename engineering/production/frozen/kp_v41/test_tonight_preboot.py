"""Preboot single-GPU driver for ENGA arm: async Engram handshake test + k24 kernel test (UD-IQ3 tensor types). argv[1] = OUT.json"""
import json, os, subprocess, sys
K = '/opt/deepseek-v41/kernels/kp_v41'
py = sys.executable
out = {}
for name, cmd in (('engram_async', [py, '-B', K + '/test_engram_async_gpu.py', sys.argv[1] + '.engram.json']),
                  ('k24', [py, '-B', K + '/iq2port/kern/test_k24_gpu.py', sys.argv[1] + '.k24.json'])):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1500)
    out[name] = dict(rc=r.returncode, tail=(r.stdout + r.stderr)[-3000:])
    print(name, 'rc', r.returncode, flush=True); print(out[name]['tail'][-1500:], flush=True)
json.dump(out, open(sys.argv[1], 'w'), indent=1)
sys.exit(0 if all(v['rc'] == 0 for v in out.values()) else 1)
