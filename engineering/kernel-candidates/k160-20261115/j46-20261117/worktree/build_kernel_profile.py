"""Seal one width3 profiling arm; CPU preparation only, never launches GPUs."""
import copy
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = Path('/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-recovery-20261027')
HANDOFF = ROOT / 'fast-correct-dspark-20261104'
PYTHON = '/opt/deepseek-v41/venv/bin/python'
sys.path.insert(0, str(ROOT))
from fingerprint import collect, sha


def create(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--native', action='store_true', help='Correct RDNA hook and probe actual four-active shape')
    args = parser.parse_args()
    revision = args.revision
    if not revision.isalnum() or not revision.startswith('kernelprofile'):
        raise ValueError('New alphanumeric kernelprofile revision required')
    arm = revision + '-C'
    client = HERE / ('profile_native_client.py' if args.native else 'profile_client.py')
    template = json.loads((HANDOFF / 'queue-boundary43-cold-diag1.json').read_text())
    row = copy.deepcopy(next(e for e in template['experiments'] if e['id'] == 'diag-C'))
    spec = json.loads((HANDOFF / 'diag-C-boot.json').read_text())
    row['id'] = arm
    row['timeout_seconds'] = 1700
    row['env']['DSV4_KERNEL_PROFILE_DIR'] = str(HANDOFF / arm / 'profile')
    row['env']['DSV4_ACCEPTANCE_TRACE_DIR'] = str(HANDOFF / arm / 'traces')
    row['env']['PYTHONPATH'] = ':'.join(map(str, (HERE / 'kernel_profile_hook', HERE, HERE / 'runtime')))
    row['env']['VLLM_RDNA_PHASE_TIMING'] = '0'
    spec['gates'] = [dict(id='provenance', required=True, timeout_seconds=90,
        command=[PYTHON, '-B', str(HERE / 'gpu_provenance.py')]),
        dict(id='profile', required=True, timeout_seconds=750,
             command=[PYTHON, '-B', str(client)])]
    spec_path = HANDOFF / (arm + '-boot.json')
    create(spec_path, spec)
    row['command'][-1] = str(spec_path)
    row['files'] = collect(HERE / 'runtime')
    for file in (spec_path, HERE / 'gpu_provenance.py', client,
                 HERE / 'kernel_profile.py', HERE / 'kernel_profile_hook/sitecustomize.py',
                 HERE / 'short_benchmark.py', ROOT / 'boot.py', ROOT / 'runner.py',
                 ROOT.parent / 'dsv4-perf-20261023/hook/sitecustomize.py'):
        row['files'][str(file)] = sha(file)
    row['required_gates'] = ['provenance', 'profile']
    row['qualification_scope'] = 'Diagnostic only: nested event/host spans, batching and actual target decisions; no throughput or physical-KV claim'
    create(HANDOFF / ('queue-boundary43-cold-' + revision + '.json'), dict(
        budget_seconds=1800, max_boots=1, state_file='state-' + revision + '.json',
        short_cache_root='/tmp/d4' + revision, experiments=[row]))
    print(json.dumps(dict(revision=revision, arm=arm, budget_seconds=1800)))


if __name__ == '__main__':
    main()
