"""DFly2 LAB hook (not prod): run the prod hook chain unchanged, then add the opt-in DFly2 dump hook
(DFLY2_DUMP_DIR) on vllm.models.deepseek_v41.amd.model. Only used by /opt/deepseek-v41/dfly2-data/launch/*."""
import os, sys
_BASE = '/opt/deepseek-v41/archive/dsv41-prod-frozen/20261211b-mhc4/c1hook/sitecustomize.py'
exec(compile(open(_BASE).read(), _BASE, 'exec'))
if os.environ.get('DFLY2_DUMP_DIR'):
    sys.path.insert(0, '/opt/deepseek-v41/dfly2-data/hook')
    _prev_dfly2 = _HOOKS.get('vllm.models.deepseek_v41.amd.model')
    _HOOKS['vllm.models.deepseek_v41.amd.model'] = lambda m, _p=_prev_dfly2: (_p(m) if _p else None, __import__('kp_dfly2_dump').install(m))
