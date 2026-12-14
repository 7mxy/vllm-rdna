"""FT29 driver: prefix_ab.py against the same-boot prod reference (prefix-cache OFF), then the tool-call gate. usage: BASE OUT"""
import json, os, subprocess, sys
B, OUT = sys.argv[1], sys.argv[2]
F = os.path.dirname(os.path.abspath(__file__))
r = subprocess.run([sys.executable, '-I', F + '/prefix_ab.py', B, OUT, F + '/prefix-ref-prod.json'])
t = subprocess.run([sys.executable, '-I', '/opt/deepseek-v41/kernels/tools/tool_call_gate.py', B, OUT + '.tools.json'], capture_output=True, text=True)
print(t.stdout[-300:], flush=True)
sys.exit(r.returncode or t.returncode)
