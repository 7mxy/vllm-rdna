"""Scheduling-independent Stage C coverage contract.

Version: splitk-coverage-v1.

Replaces the absolute `simultaneous_comparisons >= 516` clause, which measured a
GPU-scheduler co-batching coincidence, with a set of fail-closed invariants over
the retained capture evidence. The original 516 metric is still computed and
reported as a diagnostic (`concurrency_floor_met`), never as a gate.

Reconciled with an independent adversarial review. Accepted changes: distinct
`request_id` membership is required for every duplicate group and duplicate
packet evidence is rejected (anti-duplication); the reference-category rule is
retained because the campaign requires a category-coverage gate, but it is
supplemented by a per-identity concurrency-coverage floor that a raw count could
not provide. Rank scope is stated explicitly: checkpoint values are compared for
rank 0 only; four-rank coverage is attested separately by the worker gate.
"""
import collections

import torch

CONTRACT_VERSION = 'splitk-coverage-v1'
DUPLICATE_GROUP_MIN = 2
LAYERS = set(range(43))


def _groups(records, phases=None):
    """Group rows by (batch_sequence, identity); returns {(bseq, key): [records]}."""
    grouped = collections.defaultdict(list)
    for record in records:
        if phases is not None and not any(marker in record['phase'] for marker in phases):
            continue
        grouped[(record['batch_sequence'], record['key'])].append(record)
    return grouped


def _duplicate_groups(records, phases=None):
    return {group: members for group, members in _groups(records, phases).items()
            if len(members) >= DUPLICATE_GROUP_MIN}


def _categories(records):
    """{(requests_in_batch, group_size)} for c4 duplicate groups, pooled."""
    return {(members[0]['requests_in_batch'], len(members))
            for members in _duplicate_groups(records, phases=('C4',)).values()}


def reference_facts(records):
    """Derive the sealed reference facts used by the contract."""
    distinct = collections.defaultdict(set)
    for record in records:
        distinct[record['key'][1]].add(record['key'])
    return dict(keys={r['key'] for r in records},
                phases={r['phase'] for r in records},
                categories=_categories(records),
                distinct_per_layer={layer: len(keys) for layer, keys in distinct.items()})


def evaluate(records, reference, mismatches, within_counts, old_within, old_simultaneous):
    """Return the contract verdict plus diagnostics. Fails closed on any gap."""
    observed = {record['key'] for record in records}
    missing = reference['keys'] - observed
    unexpected = observed - reference['keys']

    distinct = collections.defaultdict(set)
    for record in records:
        distinct[record['key'][1]].add(record['key'])

    observed_phases = {record['phase'] for record in records}
    phases_equal = observed_phases == reference['phases']
    c1_phases = {p for p in observed_phases if 'C1' in p}
    c4_phases = {p for p in observed_phases if 'C4' in p}
    phase_layers = collections.defaultdict(set)
    for record in records:
        phase_layers[record['phase']].add(record['key'][1])

    groups = _groups(records)
    duplicate_groups = {g: m for g, m in groups.items() if len(m) >= DUPLICATE_GROUP_MIN}

    identity_complete = not missing and not unexpected

    layers_complete = (LAYERS <= set(distinct) and
                       all(len(distinct[layer]) >= reference['distinct_per_layer'].get(layer, 0)
                           for layer in LAYERS) and
                       all(within_counts.get(layer, 0) >= old_within.get(layer, 0)
                           for layer in LAYERS))

    both_paths = (bool(c1_phases) and bool(c4_phases) and phases_equal and
                  all(phase_layers[p] == LAYERS for p in observed_phases))

    # E: genuine concurrency, evidenced by the scheduler's own batch membership.
    forwards = collections.defaultdict(lambda: dict(requests=0, duplicates=0))
    for (bseq, _), members in groups.items():
        forwards[bseq]['requests'] = max(forwards[bseq]['requests'], members[0]['requests_in_batch'])
    for (bseq, _), members in duplicate_groups.items():
        forwards[bseq]['duplicates'] += 1
    real_concurrency = bool(c4_phases) and all(
        any(f['requests'] >= 2 and f['duplicates'] >= 1
            for bseq, f in forwards.items()
            if any(r['phase'] == phase and r['batch_sequence'] == bseq for r in records))
        for phase in c4_phases)

    # F: every duplicate group is byte-equal and its members are distinct requests.
    group_mismatches = []
    for (bseq, key), members in duplicate_groups.items():
        values = [m['value'] for m in members]
        if any(v.shape != values[0].shape or v.dtype != values[0].dtype or
               not _byte_equal(values[0], v) for v in values[1:]):
            group_mismatches.append(dict(batch_sequence=bseq, key=list(key)))
        if len({m['request_id'] for m in members}) != len(members):
            group_mismatches.append(dict(batch_sequence=bseq, key=list(key),
                                         reason='duplicate group members are not distinct requests'))
    within_forward_equal = not group_mismatches

    # I: no duplicated evidence. A request occupies each captured position once,
    # so (identity, request_id) is unique per run; and each
    # (phase, layer, stage, batch_sequence, rank) is exactly one retained packet.
    pair_counts = collections.Counter((r['key'], r['request_id']) for r in records)
    duplicate_rows = [list(key) + [rid] for (key, rid), count in pair_counts.items() if count > 1]
    slot_packets = collections.defaultdict(set)
    for r in records:
        slot_packets[(r['phase'], r['key'][1], r['key'][2],
                      r['batch_sequence'], r['key'][0])].add(r['packet'])
    duplicate_slots = [list(slot) for slot, names in slot_packets.items() if len(names) > 1]
    duplicated_evidence = duplicate_rows + duplicate_slots

    # G: concurrency-pattern coverage.
    identities_with_group = {key for (_, key) in duplicate_groups}
    per_identity_floor = reference['keys'] <= identities_with_group
    per_layer_per_phase = all(
        any(members[0]['key'][1] == layer for members in duplicate_groups.values()
            if members[0]['phase'] == phase)
        for phase in c4_phases for layer in LAYERS)
    categories = _categories(records)
    category_superset = all(any(observed[0] >= needed[0] and observed[1] >= needed[1]
                                for observed in categories)
                            for needed in reference['categories'])
    concurrency_coverage = per_identity_floor and per_layer_per_phase and category_superset

    simultaneous = sum(len(m) - 1 for m in groups.values() if len(m) >= DUPLICATE_GROUP_MIN)
    invariants = dict(
        A_identity_complete=identity_complete,
        B_numerical_equal=not mismatches,
        C_layers_complete=layers_complete,
        D_both_concurrency_paths=both_paths,
        E_real_concurrency=real_concurrency,
        F_within_forward_equal=within_forward_equal,
        G_concurrency_coverage=concurrency_coverage,
        I_anti_duplication=not duplicated_evidence,
    )
    passed = all(invariants.values())
    return dict(passed=passed, contract=CONTRACT_VERSION, invariants=invariants,
                missing_reference_keys=[list(k) for k in sorted(missing)],
                unexpected_keys=[list(k) for k in sorted(unexpected)],
                missing_per_identity_concurrency=(
                    [list(k) for k in sorted(reference['keys'] - identities_with_group)]),
                group_mismatches=group_mismatches,
                duplicated_evidence=duplicated_evidence,
                observed_phases=sorted(observed_phases), reference_phases=sorted(reference['phases']),
                observed_categories=sorted(categories), reference_categories=sorted(reference['categories']),
                identities=len(observed), reference_identities=len(reference['keys']),
                within_forward_comparisons=simultaneous,
                minimum_original_simultaneous=old_simultaneous,
                concurrency_floor_met=simultaneous >= old_simultaneous,
                rank_scope='rank-0 checkpoint values; four-rank coverage attested by the worker gate')


def _byte_equal(left, right):
    return torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8))
