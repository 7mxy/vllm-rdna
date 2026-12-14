"""Seal a matched A/B/C DSpark-logits/graph throughput campaign; never launch.

A = eager DSpark, original CPU/Gloo logits gather (baseline).
B = eager DSpark, GPU-resident logits gather (VLLM_RDNA_LOGITS_ALLREDUCE_GATHER=1).
C = draft FULL-graph replay, GPU-resident logits gather.

Target stays PIECEWISE, width 3, same prompts, no prefix caching. Only the two
named env flags differ; every other numerical/graph flag is inherited from the
diag-C arm. No tracing: short_benchmark counts only emitted accepted tokens.
"""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = Path('/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-recovery-20261027')
HANDOFF = ROOT / 'fast-correct-dspark-20261104'
PYTHON = '/opt/deepseek-v41/venv/bin/python'
sys.path.insert(0, str(ROOT))
from fingerprint import sha, collect
from prepare_recovery_guard import derive

ARMS = [('A', '0', '0'), ('B', '0', '1'), ('C', '1', '1')]
BUDGET = 4200


def main():
    revision = sys.argv[1] if len(sys.argv) > 1 else 'kernelgraphtput1'
    if not revision.isalnum() or not revision.startswith('kernel'):
        raise ValueError('Use alphanumeric kernel-prefixed revision')
    template = json.loads((HANDOFF / 'queue-boundary43-cold-diag1.json').read_text())
    row_template = next(e for e in template['experiments'] if e['id'] == 'diag-C')
    boot_template = json.loads((HANDOFF / 'diag-C-boot.json').read_text())
    experiments = []
    for label, full_draft, logits_ar in ARMS:
        arm = 'kernel-' + revision + '-' + label
        env = dict(row_template['env'])
        env.update(DS_WIDTH='3', FAST_ARM=label, FAST_BASE='http://127.0.0.1:18321')
        env.pop('DSV4_ACCEPTANCE_TRACE_DIR', None)
        env.pop('DSV4_PHYSICAL_KV_DIR', None)
        env['VLLM_DSV4_DSPARK_FULL_DRAFT'] = full_draft
        env['VLLM_RDNA_LOGITS_ALLREDUCE_GATHER'] = logits_ar
        spec = dict(boot_template)
        spec['gates'] = [
            dict(id='provenance', required=True, timeout_seconds=90,
                 command=[PYTHON, '-B', str(HERE / 'gpu_provenance.py')]),
            dict(id='short', required=True, timeout_seconds=600,
                 command=[PYTHON, '-B', str(HERE / 'short_benchmark.py')]),
        ]
        spec_path = HANDOFF / (arm + '-boot.json')
        with spec_path.open('x') as stream:
            json.dump(spec, stream, indent=2)
        files = {str(spec_path): sha(spec_path), str(HERE / 'gpu_provenance.py'): sha(HERE / 'gpu_provenance.py'),
                 str(HERE / 'short_benchmark.py'): sha(HERE / 'short_benchmark.py'),
                 str(ROOT / 'boot.py'): sha(ROOT / 'boot.py'), str(ROOT / 'runner.py'): sha(ROOT / 'runner.py')}
        files.update(collect(HERE / 'runtime'))
        experiments.append(dict(id=arm,
            command=[PYTHON, '-B', str(ROOT / 'boot.py'), str(spec_path)],
            cwd=str(ROOT), env=env, files=files, source_seals=[],
            timeout_seconds=1200, gpu=True, model_boot=True,
            required_gates=['provenance', 'short'],
            qualification_scope='Matched accepted-output throughput; not long/PPL/physical-KV qualification'))
    queue = dict(budget_seconds=BUDGET, max_boots=3, state_file='state-' + revision + '.json',
                 short_cache_root='/tmp/d4gt1', experiments=experiments)
    with (HANDOFF / ('queue-boundary43-cold-' + revision + '.json')).open('x') as stream:
        json.dump(queue, stream, indent=2)
    source = (HANDOFF / 'wrapper-long.py').read_bytes()
    wrapper = HANDOFF / ('wrapper-' + revision + '.py')
    with wrapper.open('x') as stream:
        stream.write(derive(source.decode(), BUDGET))
    print(json.dumps(dict(revision=revision, arms=[e['id'] for e in experiments],
                          budget_seconds=BUDGET, wrapper=str(wrapper),
                          unit_requirements={'TimeoutStartSec': BUDGET + 1200,
                              'TimeoutStopSec': 240, 'KillMode': 'control-group',
                              'ExecStopPost': str(HANDOFF / 'restore_c2.sh')})))


if __name__ == '__main__':
    main()
