"""Seal a matched eager-vs-graph physical-KV equivalence campaign; never launch.

E = eager DSpark + GPU gather; G = draft FULL graph + GPU gather. Same prompts,
same target PIECEWISE, width 3. Both capture actual target-layer physical KV
(fp8 payload+scales, consumed CSR, block tables, input-prefix SHA) at matched
phases/layers/ranks via the reviewed physical_probe hook. Because c1 greedy
decisions are bit-identical across eager/graph, matched packets must be
byte-identical; any difference localises the graph's effect on target KV.
"""
import copy
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = Path('/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-recovery-20261027')
HANDOFF = ROOT / 'fast-correct-dspark-20261104'
PYTHON = '/opt/deepseek-v41/venv/bin/python'
BUDGET = 3000
sys.path.insert(0, str(ROOT))
from fingerprint import collect, sha
from prepare_recovery_guard import derive


def main():
    revision = sys.argv[1] if len(sys.argv) > 1 else 'kernelphyskv1'
    if not revision.isalnum() or not revision.startswith('kernel'):
        raise ValueError('Use alphanumeric kernel-prefixed revision')
    template = json.loads((HANDOFF / 'queue-boundary43-cold-diag1.json').read_text())
    row_template = next(e for e in template['experiments'] if e['id'] == 'diag-C')
    boot_template = json.loads((HANDOFF / 'diag-C-boot.json').read_text())
    experiments = []
    for label, full_draft in (('E', '0'), ('G', '1')):
        arm = 'kernel-' + revision + '-' + label
        env = dict(row_template['env'])
        env.update(DS_WIDTH='3', FAST_ARM=label, FAST_BASE='http://127.0.0.1:18321',
                   VLLM_DSV4_DSPARK_FULL_DRAFT=full_draft,
                   VLLM_RDNA_LOGITS_ALLREDUCE_GATHER='1',
                   DSV4_PHYSICAL_KV_DIR=str(HANDOFF / arm / 'physical'),
                   DSV4_ACCEPTANCE_TRACE_DIR=str(HANDOFF / arm / 'traces'),
                   PYTHONPATH=':'.join(map(str, (HERE / 'physical_probe_hook', HERE, HERE / 'runtime'))))
        spec = dict(boot_template)
        spec['gates'] = [
            dict(id='provenance', required=True, timeout_seconds=90,
                 command=[PYTHON, '-B', str(HERE / 'gpu_provenance.py')]),
            dict(id='physical', required=True, timeout_seconds=500,
                 command=[PYTHON, '-B', str(HERE / 'physical_probe_client.py')]),
        ]
        spec_path = HANDOFF / (arm + '-boot.json')
        with spec_path.open('x') as stream:
            json.dump(spec, stream, indent=2)
        files = collect(HERE / 'runtime')
        for relative in ('gpu_provenance.py', 'physical_probe_client.py', 'physical_kv.py',
                         'physical_kv_hook.py', 'physical_probe_hook/sitecustomize.py',
                         'short_benchmark.py'):
            files[str(HERE / relative)] = sha(HERE / relative)
        for file in (spec_path, ROOT / 'boot.py', ROOT / 'runner.py',
                     ROOT.parent / 'dsv4-perf-20261023/hook/sitecustomize.py'):
            files[str(file)] = sha(file)
        experiments.append(dict(id=arm,
            command=[PYTHON, '-B', str(ROOT / 'boot.py'), str(spec_path)],
            cwd=str(ROOT), env=env, files=files, source_seals=[],
            timeout_seconds=1200, gpu=True, model_boot=True,
            required_gates=['provenance', 'physical'],
            qualification_scope='Matched eager-vs-graph target physical-KV capture; equivalence analysed offline'))
    with (HANDOFF / ('queue-boundary43-cold-' + revision + '.json')).open('x') as stream:
        json.dump(dict(budget_seconds=BUDGET, max_boots=2, state_file='state-' + revision + '.json',
                       short_cache_root='/tmp/d4pk1', experiments=experiments), stream, indent=2)
    source = (HANDOFF / 'wrapper-long.py').read_bytes()
    wrapper = HANDOFF / ('wrapper-' + revision + '.py')
    with wrapper.open('x') as stream:
        stream.write(derive(source.decode(), BUDGET))
    print(json.dumps(dict(revision=revision, arms=[e['id'] for e in experiments], budget_seconds=BUDGET)))


if __name__ == '__main__':
    main()
