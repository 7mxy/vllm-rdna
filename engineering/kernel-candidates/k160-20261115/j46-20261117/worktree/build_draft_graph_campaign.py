"""Seal a single independent-draft-graph pilot with restoration; never launch."""
import copy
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
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    flags = {a for a in sys.argv[1:] if a.startswith('--')}
    revision = args[0] if args else 'kerneldraftgraph1'
    if not revision.isalnum() or not revision.startswith('kerneldraftgraph'):
        raise ValueError('Use alphanumeric kerneldraftgraph-prefixed revision')
    arm = revision.replace('kerneldraftgraph', 'kernel-draftgraph')
    template = json.loads((HANDOFF / 'queue-boundary43-cold-diag1.json').read_text())
    row = copy.deepcopy(next(e for e in template['experiments'] if e['id'] == 'diag-C'))
    spec = json.loads((HANDOFF / 'diag-C-boot.json').read_text())
    row.update(id=arm, timeout_seconds=1700)
    row['env'].update(DSV4_PHYSICAL_KV_DIR=str(HANDOFF / arm / 'physical'),
        DSV4_ACCEPTANCE_TRACE_DIR=str(HANDOFF / arm / 'traces'),
        VLLM_DSV4_DSPARK_FULL_DRAFT='1',
        PYTHONPATH=':'.join(map(str, (HERE / 'physical_probe_hook', HERE, HERE / 'runtime'))))
    if '--logits-allreduce' in flags:
        # Pre-existing graph-capturable logits gather (GPU all-reduce of
        # zero-padded shards); required because the draft FULL graph otherwise
        # captures the uncapturable CPU/Gloo _all_gather_logits_rdna path.
        row['env']['VLLM_RDNA_LOGITS_ALLREDUCE_GATHER'] = '1'
    spec['gates'] = [dict(id='provenance', required=True, timeout_seconds=90,
        command=[PYTHON, '-B', str(HERE / 'gpu_provenance.py')]),
        dict(id='acceptance', required=True, timeout_seconds=300,
             command=[PYTHON, '-B', str(HERE / 'diagnostic_client.py')]),
        dict(id='physical_pilot', required=True, timeout_seconds=400,
             command=[PYTHON, '-B', str(HERE / 'physical_probe_client.py')]),
        dict(id='trace_invariants', required=True, timeout_seconds=90,
             command=[PYTHON, '-B', str(HERE / 'analyze_campaign.py'),
                      '--traces', str(HANDOFF / arm / 'traces'), '--require-diverse',
                      '--output', str(HANDOFF / arm / 'trace-analysis.json')])]
    spec_path = HANDOFF / (arm + '-boot.json')
    create(spec_path, spec)
    row['command'][-1] = str(spec_path)
    row['files'] = collect(HERE / 'runtime')
    for relative in ('gpu_provenance.py', 'diagnostic_client.py', 'short_benchmark.py',
                     'physical_probe_client.py', 'physical_kv.py', 'physical_kv_hook.py',
                     'physical_probe_hook/sitecustomize.py', 'analyze_campaign.py'):
        file = HERE / relative
        row['files'][str(file)] = sha(file)
    for file in (spec_path, ROOT / 'boot.py', ROOT / 'runner.py',
                 ROOT.parent / 'dsv4-perf-20261023/hook/sitecustomize.py'):
        row['files'][str(file)] = sha(file)
    row['required_gates'] = ['provenance', 'acceptance', 'physical_pilot', 'trace_invariants']
    row['qualification_scope'] = 'Default-off independent draft graph policy; native decisions and actual-cache capture pilot. No physical-equivalence or throughput claim until same-history target-only reference.'
    create(HANDOFF / ('queue-boundary43-cold-' + revision + '.json'), dict(
        budget_seconds=1800, max_boots=1, state_file='state-' + revision + '.json',
        short_cache_root='/tmp/d4gd1', experiments=[row]))
    print(json.dumps(dict(revision=revision, arm=arm, budget_seconds=1800)))


if __name__ == '__main__':
    main()
