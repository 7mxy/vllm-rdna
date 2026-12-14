"""Isolated d5 frontend to the unchanged, previously sealed stagej16 builder.

Same arguments as kp_prepare_stagej16.py, with EXTRA=dspark5. Adds a strict
short-output control gate before long qualification and a matched c1/c3 probe.
"""
import copy
import json
import os
from pathlib import Path
import runpy

KP = Path('/opt/deepseek-v41/kernels')
CONTROL = KP / 'prod-j24/draft-width-d3-control-20261111.json'


def main():
    if not CONTROL.is_file():
        raise RuntimeError('Record and validate the unchanged d3 control first')
    control = json.loads(CONTROL.read_text())
    if control.get('width') != 3 or not control.get('repeated_bits_equal'):
        raise RuntimeError('Expected independently repeatable width-3 control')
    namespace = runpy.run_path(str(KP / 'kp_prepare_stagej16.py'), run_name='d5_preparation_base')
    if namespace['EXTRA'] != 'dspark5':
        raise ValueError('This frontend only prepares dspark5')
    namespace['SPEC']['dspark5'] = 5
    create_original = namespace['create']

    def create(path, value):
        if path.name == f'stagej16-{namespace["REVISION"]}-boot.json':
            value = copy.deepcopy(value)
            command = value['server_command']
            assert command[command.index('--kv-cache-memory-bytes') + 1] == '3000000000'
            assert command[command.index('--max-model-len') + 1] == '131072'
            smoke = dict(id='kp_draft_smoke', timeout_seconds=420, command=[namespace['PYTHON'], '-B',
                         str(KP / 'tools/draft_width_smoke.py'), 'http://127.0.0.1:18321',
                         '{out}/draft-width-smoke.json', '--width', '5', '--reference', str(CONTROL)])
            value['gates'].insert(2, smoke)
            value['gates'].append(dict(id='kp_real_c3', timeout_seconds=600,
                command=[namespace['PYTHON'], '-B', str(KP / 'tools/real_c3_probe.py'),
                         'http://127.0.0.1:18321', '{out}/real-c1-c3.json', 'both']))
        create_original(path, value)

    # Reuse the base compiler without modifying it or patching an emitted seal.
    namespace['main'].__globals__['create'] = create
    namespace['main']()


if __name__ == '__main__':
    main()
