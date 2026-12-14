"""FT38 driver: smaller exact slice/align size. prefix_ab 3.8K/67K (A1 cold vs A2 cached sha = internal exactness; ref compare
will differ since slicing changed) then Codex window_driver for prefill 2K/8K/32K, c1, c2 (parity/text gates expected to differ). usage: BASE OUT"""
import os, subprocess, sys
B, OUT = sys.argv[1], sys.argv[2]
F = os.path.dirname(os.path.abspath(__file__))
subprocess.run([sys.executable, '-I', F + '/prefix_ab.py', B, OUT + '.prefix.json', F + '/prefix-ref-prod.json'], env=dict(os.environ, PREFIX_SIZES='1500,24000'))
sys.exit(subprocess.run([sys.executable, '-I', F + '/window_driver.py', B, OUT], env=os.environ).returncode)
