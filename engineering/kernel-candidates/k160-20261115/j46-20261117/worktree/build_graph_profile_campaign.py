"""Seal a draft-graph replay-proof profiling arm; never launch.

Reuses the proven kernel_profile hook, which spans dspark.speculator.propose,
cudagraph_utils.run_fullgraph / run_pw_graph, the RDNA attention methods and
the sparse-decode entry. With the draft FULL graph enabled, a recorded
`graph_run_fullgraph` span at c1 (and the disappearance of visible draft
attention/sparse-decode spans) is direct runtime replay evidence.
"""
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
    revision = sys.argv[1] if len(sys.argv) > 1 else 'kernelgraphprofile1'
    if not revision.isalnum() or not revision.startswith('kernel'):
        raise ValueError('Use alphanumeric kernel-prefixed revision')
    arm = revision.replace('kernelgraphprofile', 'kernel-graphprofile')
    template = json.loads((HANDOFF / 'queue-boundary43-cold-diag1.json').read_text())
    row = copy.deepcopy(next(e for e in template['experiments'] if e['id'] == 'diag-C'))
    spec = json.loads((HANDOFF / 'kernelprofile3-C-boot.json').read_text())
    row.update(id=arm, timeout_seconds=1700)
    row['env'].update(
        DSV4_KERNEL_PROFILE_DIR=str(HANDOFF / arm / 'profile'),
        DSV4_ACCEPTANCE_TRACE_DIR=str(HANDOFF / arm / 'traces'),
        VLLM_DSV4_DSPARK_FULL_DRAFT='1',
        VLLM_RDNA_LOGITS_ALLREDUCE_GATHER='1',
        PYTHONPATH=':'.join(map(str, (HERE / 'kernel_profile_hook', HERE, HERE / 'runtime'))))
    spec_path = HANDOFF / (arm + '-boot.json')
    create(spec_path, spec)
    row['command'][-1] = str(spec_path)
    row['files'] = collect(HERE / 'runtime')
    for relative in ('gpu_provenance.py', 'profile_native_client.py', 'short_benchmark.py',
                     'kernel_profile.py', 'kernel_profile_hook/sitecustomize.py'):
        row['files'][str(HERE / relative)] = sha(HERE / relative)
    for file in (spec_path, ROOT / 'boot.py', ROOT / 'runner.py',
                 ROOT.parent / 'dsv4-perf-20261023/hook/sitecustomize.py'):
        row['files'][str(file)] = sha(file)
    row['required_gates'] = ['provenance', 'profile']
    row['qualification_scope'] = 'Diagnostic replay/latency proof only; NOT throughput or physical-KV equivalence'
    create(HANDOFF / ('queue-boundary43-cold-' + revision + '.json'), dict(
        budget_seconds=1800, max_boots=1, state_file='state-' + revision + '.json',
        short_cache_root='/tmp/d4gp1', experiments=[row]))
    print(json.dumps(dict(revision=revision, arm=arm)))


if __name__ == '__main__':
    main()
