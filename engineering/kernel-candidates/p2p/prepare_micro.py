"""Build a guarded-window queue + wrapper for a GPU microbench (no model boot). Usage: prepare_micro.py <rev> <script> [K=V,...]"""
import json, os, sys
from pathlib import Path
ROOT = Path('/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-recovery-20261027'); H = ROOT / 'fast-correct-dspark-20261104'
sys.path.insert(0, str(ROOT))
from fingerprint import sha
rev, script = sys.argv[1], str(Path(sys.argv[2]).resolve())
extra = dict(kv.split('=', 1) for kv in sys.argv[3].split(',') if kv) if len(sys.argv) > 3 else {}
assert rev.isalnum() and rev.startswith('j16')
base = json.loads((H / 'queue-boundary43-cold-j16ai1.json').read_text())['experiments'][0]['env']
keep = ('LD_LIBRARY_PATH', 'ROCM_HOME', 'ROCM_PATH', 'HIP_PATH', 'HIP_ROOT_DIR', 'ROCM_SDK_ROOT', 'HIP_VISIBLE_DEVICES',
        'HSA_FORCE_FINE_GRAIN_PCIE', 'GPU_MAX_HW_QUEUES', 'OMP_NUM_THREADS', 'PYTHONFAULTHANDLER', 'PYTHONDONTWRITEBYTECODE')
env = {k: base[k] for k in keep if k in base}
env.update(extra)
py = '/opt/deepseek-v41/venv/bin/python'
row = dict(id='retrieval-' + rev, command=[py, '-B', script], cwd=str(Path(script).parent), env=env, files={script: sha(Path(script))},
           source_seals=[], timeout_seconds=int(__import__('os').environ.get('KP_MICRO_TIMEOUT', '600')), gpu=True, model_boot=False, required_gates=['p2p_gather'], requires=[],
           run_receipt=False, revision=rev, qualification_scope='kernel-perf microbench, light duty, no model')
seal_paths = json.loads(os.environ.get('KP_MICRO_SEAL_FILES', '[]'))
if not isinstance(seal_paths, list) or not all(isinstance(p, str) for p in seal_paths):
    raise ValueError('KP_MICRO_SEAL_FILES must be a JSON list of absolute file paths')
for name in seal_paths:
    path = Path(name)
    if not path.is_absolute() or not path.is_file():
        raise ValueError('Extra seal must name an existing absolute file: ' + name)
    row['files'][str(path)] = sha(path)
q = dict(budget_seconds=int(__import__('os').environ.get('KP_MICRO_TIMEOUT', '600')) + 600, max_boots=1, state_file='state-' + rev + '.json', short_cache_root='/tmp/d4' + rev, experiments=[row])
for name, text in (('queue-boundary43-cold-%s.json' % rev, json.dumps(q, indent=2)), ('wrapper-%s.py' % rev, (H / 'wrapper-base-j20.py').read_text())):
    with (H / name).open('x') as stream:
        stream.write(text)
print('prepared', rev)
