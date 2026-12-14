"""Prepare BLAS-only cold-start repeats using the unchanged stagej16 compiler.

Adds the frozen d3 short-output control, matched c1/c3 and cold 8K prefill
checks. Does not enable d5, change production, or alter the candidate kernel.
"""
import copy
from pathlib import Path
import runpy

KP = Path('/opt/deepseek-v41/kernels')
CONTROL = KP / 'prod-j24/draft-width-d3-control-20261111.json'


def main():
    namespace = runpy.run_path(str(KP / 'kp_prepare_stagej16.py'), run_name='blas_repeat_base')
    if namespace['EXTRA'] != 'dspark3' or namespace['SCOPE'] != 'all':
        raise ValueError('BLAS qualification repeats require dspark3 and all exactness gates')
    overrides = namespace['OVERRIDES']
    if overrides.get('DSV4_KP_MM_STAGGER') != '1' or overrides.get('DSV4_KP_MM_MAX_M') != '4':
        raise ValueError('Repeat the identical MAX_M=4 candidate, not a width or eligibility extension')
    if not CONTROL.is_file():
        raise RuntimeError('Frozen J24 d3 control is missing')
    create_original = namespace['create']

    def create(path, value):
        if path.name == f'stagej16-{namespace["REVISION"]}-boot.json':
            value = copy.deepcopy(value)
            command = value['server_command']
            assert command[command.index('--kv-cache-memory-bytes') + 1] == '3000000000'
            assert command[command.index('--max-model-len') + 1] == '131072'
            assert command[command.index('--max-num-seqs') + 1] == '4'
            value['gates'].insert(2, dict(id='kp_blas_smoke', timeout_seconds=420,
                command=[namespace['PYTHON'], '-B', str(KP / 'tools/draft_width_smoke.py'),
                         'http://127.0.0.1:18321', '{out}/blas-smoke.json', '--width', '3', '--reference', str(CONTROL)]))
            value['gates'].append(dict(id='kp_real_c3', timeout_seconds=600,
                command=[namespace['PYTHON'], '-B', str(KP / 'tools/real_c3_probe.py'),
                         'http://127.0.0.1:18321', '{out}/real-c1-c3.json', 'both']))
            value['gates'].append(dict(id='kp_prefill_8k', timeout_seconds=180,
                command=[namespace['PYTHON'], '-B', str(KP / 'tools/prefill_probe.py'),
                         'http://127.0.0.1:18321', '8000']))
        create_original(path, value)

    namespace['main'].__globals__['create'] = create
    namespace['main']()


if __name__ == '__main__':
    main()
