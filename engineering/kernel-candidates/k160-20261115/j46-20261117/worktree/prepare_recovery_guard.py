"""Derive a sealed, one-experiment launcher; never stop services or launch GPUs.

Reuse the proven stop/drain/lock/restore implementation without mutating it.
Remove only its superseded absolute research deadline. Relative per-unit bounds,
identity checks, ownership checks, and independent restoration remain mandatory.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path

HANDOFF = Path('/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-recovery-20261027/fast-correct-dspark-20261104')
EXPECTED_TEMPLATE_SHA = '1f09c3a870a6d5b59c762efd2d66c063c07269cbf046b75e29fe1889e50cd699'


def derive(source, budget):
    replacements = {
        "    if time.time() > 1793811075:\n        raise RuntimeError('Insufficient remaining campaign time')\n": '',
        'runner.wait(timeout=8139)': f'runner.wait(timeout={budget + 60})',
        "'User 2026-11-04T14:36:15Z bounded FAST+CORRECT+DSPARK campaign'":
            "'User 2026-11-04T18:20:48Z DSpark kernel recovery; bounded independent unit, no overall deadline'",
    }
    for old, new in replacements.items():
        if source.count(old) != 1:
            raise ValueError('Launcher template changed; review required: ' + old)
        source = source.replace(old, new)
    ast.parse(source)
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('revision')
    args = parser.parse_args()
    if not args.revision.isalnum() or not args.revision.startswith('kernel'):
        raise ValueError('Use new alphanumeric kernel-prefixed revision')
    queue = HANDOFF / ('queue-boundary43-cold-' + args.revision + '.json')
    data = json.loads(queue.read_text())
    if len(data['experiments']) != 1 or data['max_boots'] != 1:
        raise ValueError('Exactly one experiment per restoration cycle required')
    budget = data['budget_seconds']
    if not isinstance(budget, int) or budget <= 0:
        raise ValueError('Positive bounded per-unit budget required')
    if data['experiments'][0]['timeout_seconds'] > budget:
        raise ValueError('Experiment cannot fit its own unit budget')
    if (HANDOFF / data['experiments'][0]['id']).exists():
        raise FileExistsError('Existing results must never be overwritten')
    source = (HANDOFF / 'wrapper-long.py').read_bytes()
    if hashlib.sha256(source).hexdigest() != EXPECTED_TEMPLATE_SHA:
        raise ValueError('Preserved proven launcher hash changed')
    wrapper = HANDOFF / ('wrapper-' + args.revision + '.py')
    text = derive(source.decode(), budget)
    with wrapper.open('x') as stream:
        stream.write(text)
    print(json.dumps(dict(wrapper=str(wrapper), sha256=hashlib.sha256(text.encode()).hexdigest(),
        revision=args.revision, budget_seconds=budget,
        unit_requirements={'RuntimeMaxSec': budget + 1200, 'TimeoutStopSec': 240,
            'KillMode': 'control-group', 'ExecStopPost': str(HANDOFF / 'restore_c2.sh')},
        next='Preflight only first. Independently verify C2 restoration after each unit.')))


if __name__ == '__main__':
    main()
