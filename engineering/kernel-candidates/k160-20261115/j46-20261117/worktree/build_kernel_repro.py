"""Build a sealed single-experiment queue for the kernel-only determinism probe.

Reuses the proven ROCm environment from an existing queue but strips the model
boot/capture variables and points PYTHONPATH only at the runtime source tree.
Never launches anything; prepare_recovery_guard.py derives the wrapper.
"""
import hashlib
import json
import sys
from pathlib import Path

HANDOFF = Path('/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-recovery-20261027/fast-correct-dspark-20261104')
HERE = Path('/opt/deepseek-v41/historical-projects/dsv4-fast-correct-dspark-20261104')
PYTHON = '/opt/deepseek-v41/venv/bin/python'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    revision = sys.argv[1]
    if not revision.isalnum() or not revision.startswith('kernel'):
        raise ValueError('Use a new alphanumeric kernel-prefixed revision')
    repro = HERE / 'kernel_repro_mxfp4_determinism.py'
    template = json.loads(
        (HANDOFF / 'queue-boundary43-cold-kerneltargetref15.json').read_text()
    )['experiments'][0]
    env = dict(template['env'])
    for key in list(env):
        if key.startswith('DSV4_') or key in (
            'FAST_ARM', 'DS_WIDTH', 'EAGER', 'PORT', 'FAST_BASE', 'PREFIX_FLAG',
            'ARM_OUT',
        ):
            env.pop(key, None)
    env['PYTHONPATH'] = str(HERE / 'runtime')
    arm = 'kernel-' + revision + '-T'
    experiment = dict(
        id=arm,
        command=[PYTHON, '-B', str(repro)],
        cwd=str(HERE),
        env=env,
        files={str(repro): sha(repro)},
        source_seals=[],
        timeout_seconds=300,
        gpu=True,
        model_boot=False,
        required_gates=['kernel_probe_ran'],
        qualification_scope='Kernel-only GPU determinism probe; not a model or performance qualification',
    )
    (HANDOFF / ('queue-boundary43-cold-' + revision + '.json')).write_text(
        json.dumps(dict(
            budget_seconds=1200, max_boots=1,
            state_file='state-' + revision + '.json',
            short_cache_root='/tmp/d4kr', experiments=[experiment],
        ), indent=2)
    )
    print(json.dumps(dict(revision=revision, queue='queue-boundary43-cold-' + revision + '.json',
        repro=sha(repro), env_keys=len(env))))


if __name__ == '__main__':
    main()
