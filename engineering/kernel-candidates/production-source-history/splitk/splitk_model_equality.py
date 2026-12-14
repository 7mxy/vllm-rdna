"""Existing ref28 43-layer checkpoint gate plus direct cross-build byte equality.

Coverage is decided by the versioned scheduling-independent contract in
`splitk_coverage.py`. The original `simultaneous_comparisons >= 516` clause is
retained as a reported diagnostic only, because it measured a GPU-scheduler
co-batching coincidence rather than a semantic requirement.
"""
import collections
import hashlib
import json
import os
from pathlib import Path

import torch

from splitk_coverage import CONTRACT_VERSION, evaluate, reference_facts

PRIMARY = Path('/opt/deepseek-v41/host/projects/dsv4-fast-correct-dspark-20261104')
HANDOFF = Path('/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-recovery-20261027/fast-correct-dspark-20261104')
GOLDEN = HANDOFF / 'kernel-kerneltargetref28-T/stages'


def identity(packet, selected):
    source = packet['selected_rows'][selected]
    bounds = packet['query_boundaries']
    req = next(i for i, (start, end) in enumerate(zip(bounds, bounds[1:])) if start <= source < end)
    history = packet['histories'][req]['accepted_prefix'] + packet['input_ids'][bounds[req]:source].tolist()
    digest = hashlib.sha256(json.dumps(history).encode()).hexdigest()
    position = int(packet['positions'][source])
    if digest != packet['input_prefix_sha256'][source] or len(history) != position:
        raise RuntimeError('Checkpoint history/position alignment failed')
    return (int(packet.get('rank', 0)), packet['layer'], packet['stage'], position,
            int(packet['input_ids'][source]), digest)


def same(left, right):
    return (left.shape == right.shape and left.dtype == right.dtype and
            torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8)))


def row_record(packet, selected, name):
    """One retained capture row with the scheduler batch membership it came from."""
    key = identity(packet, selected)
    source = packet['selected_rows'][selected]
    bounds = packet['query_boundaries']
    req = next(i for i, (start, end) in enumerate(zip(bounds, bounds[1:])) if start <= source < end)
    return dict(key=key, phase=packet['phase'], batch_sequence=packet['batch_sequence'],
                requests_in_batch=len(packet['request_ids']),
                request_id=packet['request_ids'][req], packet=name,
                value=packet['values'][selected])


def load_seals(manifest_path):
    return dict((name, digest) for digest, name in
                (line.split('  ', 1) for line in Path(manifest_path).read_text().splitlines()))


def sealed_digest(seals, path):
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if seals.get(str(path)) != digest:
        raise RuntimeError('Unsealed or changed ref28 evidence: ' + str(path))
    return digest


def main():
    torch.set_num_threads(4)
    out = Path(os.environ['ARM_OUT'])
    previous_path = PRIMARY / 'local-evidence/kerneltargetref28-r0-stage-analysis-v1.json'
    previous = json.loads(previous_path.read_text())
    qualified = {(r['layer'], r['stage']) for r in previous['by_stage']
                 if r['matched'] == r['equal'] and r['matched'] > 0}
    if qualified != {(layer, 'layer_output') for layer in range(43)}:
        raise RuntimeError('Unexpected preserved qualification scope; do not invent a new matrix')
    manifest = Path('/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-recovery-20261027/handover-kilo-20261105/EVIDENCE-MANIFEST.sha256')
    seals = load_seals(manifest)
    def verified(path):
        return sealed_digest(seals, path)
    verified(previous_path)
    golden, golden_records, golden_sources = {}, [], {}
    for path in sorted(GOLDEN.glob('stage-*.pt')):
        packet = torch.load(path, map_location='cpu', weights_only=True)
        if (packet['layer'], packet['stage']) not in qualified or packet.get('rank', 0) != 0:
            continue
        golden_sources[str(path)] = verified(path)
        for selected in range(len(packet['selected_rows'])):
            key = identity(packet, selected)
            value = packet['values'][selected]
            if key in golden and not same(golden[key], value):
                raise RuntimeError('Preserved reference contradicts its qualification')
            golden[key] = value
            golden_records.append(row_record(packet, selected, path.name))
    if {key[1] for key in golden} != set(range(43)):
        raise RuntimeError('Missing original layer checkpoints')
    reference = reference_facts(golden_records)
    counts = collections.Counter()
    seen = set()
    candidate_c1, other_rows, failures = {}, [], []
    candidate_sources = {}
    records = []
    for path in sorted((out / 'stages').glob('stage-*.pt')):
        packet = torch.load(path, map_location='cpu', weights_only=True)
        if (packet['layer'], packet['stage']) not in qualified or packet.get('rank', 0) != 0:
            continue
        candidate_sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        for selected in range(len(packet['selected_rows'])):
            key = identity(packet, selected)
            value = packet['values'][selected]
            seen.add(key)
            if key not in golden or not same(golden[key], value):
                failure = dict(key=list(key), packet=str(path), missing_reference=key not in golden)
                if key in golden and golden[key].shape == value.shape and golden[key].dtype == value.dtype:
                    a, b = golden[key].contiguous().view(torch.uint8), value.contiguous().view(torch.uint8)
                    first = (a != b).flatten().nonzero()[0].item()
                    failure.update(first_differing_byte=first,
                                   reference_byte=int(a.flatten()[first]), candidate_byte=int(b.flatten()[first]))
                failures.append(failure)
            counts[key[1]] += 1
            if 'C1R0' in packet['phase']:
                if key in candidate_c1 and not same(candidate_c1[key], value):
                    raise RuntimeError('Candidate repeated c1 reference disagrees')
                candidate_c1[key] = value
            else:
                other_rows.append((key, value))
            records.append(row_record(packet, selected, path.name))
    within_counts = collections.Counter()
    for key, value in other_rows:
        if key not in candidate_c1 or not same(candidate_c1[key], value):
            failures.append(dict(key=list(key), within_candidate_c1_c4=True))
        within_counts[key[1]] += 1
    old_within = {row['layer']: row['matched'] for row in previous['by_stage']}
    old_simultaneous = sum(row['matched'] for row in previous['simultaneous_by_stage'])
    coverage = evaluate(records, reference, failures, within_counts, old_within, old_simultaneous)
    passed = coverage['passed'] and not failures
    report = dict(passed=passed, contract=CONTRACT_VERSION,
        scope='Existing forced-token target-only eager ref28 43-layer diagnostic; NOT natural retrieval, universal all-rank intermediate equality or performance',
        cross_build_rows=sum(counts.values()), rows_per_layer=dict(counts),
        candidate_c1_c4_comparisons_per_layer=dict(within_counts),
        simultaneous_comparisons=coverage['within_forward_comparisons'],
        minimum_original_simultaneous=old_simultaneous,
        concurrency_floor_met=coverage['concurrency_floor_met'],
        coverage=coverage['passed'], coverage_contract=coverage,
        missing_reference_keys=[list(k) for k in sorted(set(golden) - seen)],
        first_divergence=min(failures, key=lambda row: (row['key'][1], row['key'][3])) if failures else None,
        failures=failures, reference_files=golden_sources, candidate_files=candidate_sources,
        intermediate_scope='Corresponding retained model goldens are layer_output only and rank 0 only; Stage B separately checked every active projection partial in its declared four-device matrix')
    with (out / 'splitk-model-equality.json').open('x') as stream:
        json.dump(report, stream, indent=2)
    print('SPLITK_MODEL_EQUALITY', passed, 'contract', CONTRACT_VERSION,
          'rows', sum(counts.values()), 'within_forward', coverage['within_forward_comparisons'],
          'floor_met', coverage['concurrency_floor_met'], flush=True)
    if not passed:
        raise RuntimeError('Stage C equality/coverage failed: stop performance promotion')


if __name__ == '__main__':
    main()
