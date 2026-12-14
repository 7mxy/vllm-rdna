#!/usr/bin/env python3
"""Portable CPU-only replay of published scalar/ordering tests; no native mode.

Only fixture/helper CPU entry points are executed. Original test snapshots are
unchanged: AST rebinding resolves their original machine-specific source paths.
No vLLM import, GPU enumeration, model request, compilation or service operation.
"""
import ast
import argparse
import json
import os
from pathlib import Path
import sys
import unittest

os.environ['HIP_VISIBLE_DEVICES'] = ''
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['ROCR_VISIBLE_DEVICES'] = ''
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'cpu-results'


def load_cpu_snapshot(filename, bindings):
    path = ROOT / 'tests' / filename
    module = ast.parse(path.read_text(), filename=str(path))
    body = []
    for node in module.body:
        # Native entry points are deliberately unavailable in this runner.
        if isinstance(node, ast.FunctionDef) and node.name == 'native':
            continue
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
            if isinstance(node.test.left, ast.Name) and node.test.left.id == '__name__':
                continue
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in bindings:
                node = ast.parse(f'{name} = Path({str(bindings[name])!r})').body[0]
        body.append(node)
    namespace = {'__file__': str(path), '__name__': 'published_cpu_snapshot'}
    exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), str(path), 'exec'), namespace)
    return namespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scalar-only', action='store_true', help='Run standard-library checks only; explicitly skip PyTorch helper tests')
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    tree = ROOT / 'source' / 'tie2'
    contract = load_cpu_snapshot('topk_contract_regression.py', {'TREE': tree})
    contract['cpu'](OUTPUT / 'contract.json')
    offset = load_cpu_snapshot('topk_offset_regression.py', {'TREE': tree})['cpu']()
    assert offset['passed'] and offset['cpu_scalar_cases'] == 496
    (OUTPUT / 'offset.json').write_text(json.dumps(offset, indent=2) + '\n')
    print(json.dumps(offset))

    controls = json.loads((ROOT / 'CONTROLS.json').read_text())
    plan = json.loads((ROOT / 'configs' / 'R20-PLAN.json').read_text())
    for arm, label in [('OFF', 'r20off'), ('ON', 'r20on')]:
        flags = plan['flags_' + arm.lower()]
        for key, value in flags.items():
            assert controls['corrected_arms'][arm][key] == value
            assert plan['boots'][label]['env'][key] == value
        boot = json.loads((ROOT / 'configs' / f'r20-{label}-boot.json').read_text())
        expectations = []
        def walk(item):
            if isinstance(item, dict):
                if 'QUAL_EXPECT_FLAGS' in item:
                    expectations.append(json.loads(item['QUAL_EXPECT_FLAGS']))
                for value in item.values():
                    walk(value)
            elif isinstance(item, list):
                for value in item:
                    walk(value)
        walk(boot)
        assert expectations and all(value == flags for value in expectations)
    print('Corrected OFF/ON flags, boot environments and nonempty assertions: passed')

    retrieval = {}
    for label, recovered in [('baseline', 6), ('tie2', 5)]:
        single = json.loads((ROOT / 'evidence' / f'qual-{label}-single.json').read_text())
        concurrent = json.loads((ROOT / 'evidence' / f'qual-{label}-concurrent.json').read_text())
        assert sum(bool(attempt['recovered']) for attempt in single['attempts']) == recovered
        assert sum(bool(attempt['exact_match']) for attempt in single['attempts']) == 0
        assert sum(bool(attempt['recovered']) for attempt in concurrent['attempts']) == 2
        groups = {}
        for key in single['keys']:
            attempts = [attempt for attempt in single['attempts'] if attempt['key'] == key]
            assert len(attempts) == 3
            assert len({attempt['prompt_sha256'] for attempt in attempts}) == 1
            distinct = len({tuple(attempt['token_ids']) for attempt in attempts})
            assert distinct == 3
            groups[key] = {'distinct_sequences': distinct,
                'distinct_first_tokens': len({attempt['token_ids'][0] for attempt in attempts})}
        retrieval[label] = {'single_recovered': recovered, 'single_strict_exact': 0,
            'concurrent_recovered': 2, 'repeats': groups}
    print(json.dumps({'recorded_model_evidence_consistency': retrieval}))

    if args.scalar_only:
        print('SKIPPED (explicit --scalar-only): 3 PyTorch ordering-helper tests; historical results retained in evidence/final-report.json')
        return 0

    order = load_cpu_snapshot('test_prefill_order_only.py', {
        'SOURCE': ROOT / 'source' / 'r20' / 'attention.py', 'HERE': ROOT / 'configs',
    })
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(order['OrderOnlyTest'])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    assert not order['torch'].cuda.is_initialized()
    return not result.wasSuccessful()


if __name__ == '__main__':
    sys.exit(main())
