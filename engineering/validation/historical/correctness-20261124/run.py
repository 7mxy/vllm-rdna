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

state = {'status': 'running', 'started': recovery.stamp(),
         'purpose': 'Isolate historical baseline drift from routing changes; no performance tuning'}
recovery.save('state.json', state)
marker = HERE / 'enable-moe-compare'
marker.unlink(missing_ok=True)
try:
    deadline = time.monotonic() + 1200
    while not (recovery.active('dsv4-c2.service') == 'active' and recovery.healthy()):
        if time.monotonic() > deadline:
            raise RuntimeError('Production not healthy; refusing GPU window')
        time.sleep(10)
    args = [str(WORK / 'arm.sh'), 'D1-baseline-repeat-moe-compare', 'serve_v41_iq_034.sh', '',
            'MNBT=2048', 'IQ_ROUTE=0', 'IQ_GROUP_CAP=0', 'FAST=0', 'FAST_EXPERTS_INT8=0', 'FAST_DENSE_Q8=0',
            f'IQ_ROUTE_LIB=/opt/deepseek-v41/kernels/kp_v41/route/build/r2/kp_route_r2.so',
            f'IQ_COMPARE_MARKER={marker}', f'CORRECTNESS_DRIVER={HERE}/driver.py']
    proc = sp.run(args)
    state.update(exit_code=proc.returncode, status='finished' if proc.returncode == 0 else 'correctness_failure_documented')
    pointer = HERE / 'out-dir'
    if pointer.exists():
        out = Path(pointer.read_text().strip())
        state['out'] = str(out)
        if (out / 'correctness.json').exists():
            state['result'] = json.loads((out / 'correctness.json').read_text())
except BaseException as e:
    state.update(status='failed', reason=repr(e))
    raise
finally:
    marker.unlink(missing_ok=True)
    state['updated'] = recovery.stamp()
    recovery.save('state.json', state)
    recovery.recover()
    with open(WORK / 'RUNLOG.md', 'a') as log:
        log.write('\n- Correctness investigation outcome: ' + json.dumps(state) + '\n')
