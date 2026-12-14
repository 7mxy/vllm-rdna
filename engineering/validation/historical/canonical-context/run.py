"""Durable single-arm correctness investigation; recovery reuses the tested owner guard."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
spec = importlib.util.spec_from_file_location('recovery', WORK / 'overnight-20261124/campaign.py')
recovery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recovery)
recovery.HERE = HERE

if sys.argv[1:] == ['recover']:
    recovery.recover()
    raise SystemExit(0)
if sys.argv[1:] != ['run']:
    raise SystemExit('usage: run.py run|recover')

state = {'status': 'waiting for optimized benchmark', 'started': recovery.stamp()}
recovery.save('state.json', state)
try:
    while recovery.active('v41-canonical-ab.service') in ('active', 'activating', 'deactivating'):
        time.sleep(15)
    ab = json.loads((WORK / 'canonical-ab/state.json').read_text())
    if ab['status'] != 'benchmarks complete' or not recovery.healthy():
        raise RuntimeError('benchmark or production health dependency incomplete')
    state['status'] = 'checking 2x125K'
    recovery.save('state.json', state)
    ref = WORK / 'ref/ref-C7-deterministic-optimized.json'
    rc = sp.run([str(WORK / 'arm.sh'), 'C8-deterministic-context', 'serve_v41_iq_034.sh', '',
                 'MNBT=2048', 'MAXLEN=147456', 'IQ_STREAM_LOAD=1', 'INDEXER_DETERMINISTIC=1',
                 'IQ_ROUTE=1', 'IQ_GROUP_CAP=1', 'IQ_RELEASE_TEMPS=1',
                 'IQ_ROUTE_LIB=/opt/deepseek-v41/kernels/kp_v41/route/build/r2/kp_route_r2.so',
                 f'REF_COMPARE={ref}', 'LONGCTX_N=2','LONGCTX_TOK=125000','LONGCTX_GATE_TOK=132000',
                 'LONGCTX_GEN=256','LONGCTX_TIMEOUT=5400','LONGCTX_PREFERRED=1',
                 f'LONGCTX_DRIVER={WORK}/overnight-20261124/long_bench.py']).returncode
    state['exit_code'] = rc
    if (HERE / 'out-dir').exists():
        out = Path((HERE / 'out-dir').read_text().strip())
        state['out'] = str(out)
        if (out / 'longctx.json').exists():
            state['context'] = json.loads((out / 'longctx.json').read_text())
    state['status'] = 'passed' if rc == 0 and state.get('context', {}).get('pass') else 'failed'
except Exception as e:
    state.update(status='stopped',reason=repr(e))
finally:
    recovery.recover()
    state['updated'] = recovery.stamp()
    recovery.save('state.json', state)
    with (WORK / 'RUNLOG.md').open('a') as f:
        print('Canonical context outcome', json.dumps(state), file=f)
