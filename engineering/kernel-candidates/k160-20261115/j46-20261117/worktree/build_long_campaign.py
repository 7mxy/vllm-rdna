"""Build bounded long-context qualification only after acceptance traces pass."""
import argparse
import datetime
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = Path('/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-recovery-20261027')
HANDOFF = ROOT / 'fast-correct-dspark-20261104'
PYTHON = '/opt/deepseek-v41/venv/bin/python'
BENCH = Path('/opt/deepseek-v41/historical-projects/deepseek-v4-v620-llamacpp/scripts/bench-vllm-ref36-long-concurrency.py')
sys.path.insert(0, str(ROOT))
from fingerprint import collect, sha
from analyze_campaign import trace_summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--width', type=int, choices=[3, 5], required=True)
    args = parser.parse_args()
    trace = trace_summary(HANDOFF / 'diag-C/traces')
    assert trace['verification_rows'] > 0 and not trace['failures'], 'Speculative short acceptance gate failed'
    assert trace['logical_commit_rows'] > 0
    # Keep the published nominal wall cap inside the fixed GPU stop deadline.
    gpu_stop = datetime.datetime.fromisoformat('2026-11-04T18:16:15+00:00').timestamp()
    remaining = int(gpu_stop - time.time() - 360)  # owned cleanup + restore margin
    if remaining < 3600:
        raise RuntimeError('Insufficient remaining time for the complete bounded long matrix')
    template = json.loads((HANDOFF / 'queue-boundary43-cold-short1.json').read_text())
    experiments = []
    for label in ('A', 'B', 'C'):
        row = next(e for e in template['experiments'] if e['id'] == 'short-' + label)
        spec = json.loads(Path(row['command'][-1]).read_text())
        if label == 'C':
            spec['server_command'][-1] = json.dumps(dict(method='dspark', num_speculative_tokens=args.width))
            row['env']['DS_WIDTH'] = str(args.width)
        row['env'].pop('DSV4_ACCEPTANCE_TRACE_DIR', None)
        row['env']['QUAL_BASE'] = 'http://127.0.0.1:18321'
        gates = [dict(id='provenance', required=True, timeout_seconds=90,
            command=[PYTHON, '-B', str(HERE / 'gpu_provenance.py')]),
            dict(id='long_single', required=True, timeout_seconds=1250,
            command=[PYTHON, '-B', str(HERE / 'long_benchmark.py')])]
        if label in ('B', 'C'):
            gates += [dict(id='concurrent4', required=True, timeout_seconds=1100,
                command=[PYTHON, '-B', str(BENCH), '--base-url', 'http://127.0.0.1:18321',
                         '--model', 'dsv4-flash', '--indices', '0,1,2,3',
                         '--target-tokens', '59000', '--max-tokens', '64',
                         '--output', '{out}/concurrency4.json']),
                dict(id='ppl', required=False, timeout_seconds=250,
                command=[PYTHON, '-B', str(ROOT / 'final-qual-20261104/ppl_driver.py')])]
        spec['gates'] = gates
        path = HANDOFF / ('long-' + label + '-boot.json')
        path.write_text(json.dumps(spec, indent=2))
        row['id'] = 'long-' + label
        row['command'][-1] = str(path)
        row['timeout_seconds'] = 3200 if label in ('B', 'C') else 2100
        row['files'] = collect(Path(row['env']['CAMPAIGN_TREE']))
        for file in (path, HERE / 'gpu_provenance.py', HERE / 'long_benchmark.py', BENCH,
                     ROOT / 'final-qual-20261104/ppl_driver.py', ROOT / 'boot.py', ROOT / 'runner.py'):
            row['files'][str(file)] = sha(file)
        row['required_gates'] = ['provenance', 'long_single']
        if label in ('B', 'C'):
            row['required_gates'].append('concurrent4')
        row['qualification_scope'] = 'original strict64-token retrieval, repeated prompt sequences, actual first-token SSE timing; original mixed-depth concurrency and matched microPPL'
        experiments.append(row)
    budget = min(remaining, 8600)
    # Bounds must fit worst-case, not an optimistic sum of historical runtimes.
    # Launch each arm independently if necessary instead of skipping unseen arms.
    queue = dict(budget_seconds=budget, max_boots=3, state_file='state-long1.json',
                 short_cache_root='/tmp/d4fastlong', experiments=experiments)
    (HANDOFF / 'queue-boundary43-cold-long1.json').write_text(json.dumps(queue, indent=2))
    wrapper = (HANDOFF / 'wrapper.py').read_text()
    wrapper = wrapper.replace('runner.wait(timeout=5200)',
                              'runner.wait(timeout=%d)' % (budget + 60))
    (HANDOFF / 'wrapper-long.py').write_text(wrapper)
    short = Path('/tmp/d4fastlong')
    if short.exists() or short.is_symlink():
        raise FileExistsError(short)
    short.symlink_to(HERE / 'local-evidence/cache')
    print(json.dumps(dict(revision='long1', arms=['A', 'B', 'C'], budget_seconds=budget,
                         remaining_seconds=remaining, selected_width=args.width)))


if __name__ == '__main__':
    main()
