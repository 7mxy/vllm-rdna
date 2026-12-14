"""Seal a diagnostic-only corrected C/B pair after short campaign restoration."""
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = Path('/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-recovery-20261027')
HANDOFF = ROOT / 'fast-correct-dspark-20261104'
PYTHON = '/opt/deepseek-v41/venv/bin/python'
sys.path.insert(0, str(ROOT))
from fingerprint import collect, sha


def main():
    old = json.loads((HANDOFF / 'queue-boundary43-cold-short1.json').read_text())
    experiments = []
    for label in ('C', 'B'):
        row = next(e for e in old['experiments'] if e['id'] == 'short-' + label)
        spec = json.loads(Path(row['command'][-1]).read_text())
        if label == 'C':
            spec['server_command'][-1] = json.dumps(dict(method='dspark', num_speculative_tokens=3))
            row['env']['DS_WIDTH'] = '3'
        spec['gates'] = [dict(id='provenance', required=True, timeout_seconds=90,
            command=[PYTHON, '-B', str(HERE / 'gpu_provenance.py')]),
            dict(id='short_repeat', required=True, timeout_seconds=600,
            command=[PYTHON, '-B', str(HERE / 'short_benchmark.py')]),
            dict(id='accepted_token_trace', required=True, timeout_seconds=600,
            command=[PYTHON, '-B', str(HERE / 'diagnostic_client.py')])]
        # Width5 nearly fills VRAM; never add a separate GPU-context replay on
        # top of speculative model memory. The target-only boot has headroom.
        if label == 'B':
            spec['gates'].insert(1, dict(id='native_decode_replay', required=True, timeout_seconds=120,
                command=[PYTHON, '-B', str(HERE / 'native_decode_replay.py')]))
        path = HANDOFF / ('diag-' + label + '-boot.json')
        path.write_text(json.dumps(spec, indent=2))
        row['id'] = 'diag-' + label
        row['command'][-1] = str(path)
        row['timeout_seconds'] = 2100
        row['env']['DSV4_ACCEPTANCE_TRACE_DIR'] = str(HANDOFF / row['id'] / 'traces')
        row['files'] = collect(HERE / 'runtime')
        for file in (path, HERE / 'gpu_provenance.py', HERE / 'diagnostic_client.py',
                     HERE / 'short_benchmark.py', HERE / 'native_decode_replay.py', ROOT / 'boot.py', ROOT / 'runner.py'):
            row['files'][str(file)] = sha(file)
        row['required_gates'] = ['provenance', 'short_repeat', 'accepted_token_trace']
        if label == 'B':
            row['required_gates'].append('native_decode_replay')
        row['qualification_scope'] = 'diagnostic only: native tie replay, exact target decisions, positions, logical cache commit; synchronized, not throughput'
        experiments.append(row)
    queue = dict(budget_seconds=4500, max_boots=2, state_file='state-diag1.json',
                 short_cache_root='/tmp/d4fastdiag', experiments=experiments)
    (HANDOFF / 'queue-boundary43-cold-diag1.json').write_text(json.dumps(queue, indent=2))
    short = Path('/tmp/d4fastdiag')
    if short.exists() or short.is_symlink():
        raise FileExistsError(short)
    short.symlink_to(HERE / 'local-evidence/cache')
    print(json.dumps(dict(revision='diag1', arms=['C-width3', 'B'], budget_seconds=4500)))


if __name__ == '__main__':
    main()
