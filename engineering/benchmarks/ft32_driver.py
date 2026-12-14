"""FT32 debug driver: prefix_ab at ~3.8K and ~67K only (vs same-boot cache-off ref). usage: BASE OUT"""
import os, subprocess, sys
B, OUT = sys.argv[1], sys.argv[2]
F = os.path.dirname(os.path.abspath(__file__))
env = dict(os.environ, PREFIX_SIZES='1500,24000')
sys.exit(subprocess.run([sys.executable, '-I', F + '/prefix_ab.py', B, OUT, F + '/prefix-ref-prod.json'], env=env).returncode)
