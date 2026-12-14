"""LAB (dsv41-ar-opt): arm0 sitecustomize unchanged, then put the lab lib dir FIRST on sys.path so `import kp_v41_dmaar`
resolves to the RS-capable wrapper. Only active with DSV4_KP_DMA_AR_RS=1."""
import os, sys
_ORIG = '/opt/deepseek-v41/frozen/arm0hook/sitecustomize.py'
exec(compile(open(_ORIG).read(), _ORIG, 'exec'))
if os.environ.get('DSV4_KP_DMA_AR_RS') == '1' or os.environ.get('DSV4_KP_P2P_AR') == '1':
    sys.path.insert(0, '/opt/deepseek-v41/frozen/arlib')
