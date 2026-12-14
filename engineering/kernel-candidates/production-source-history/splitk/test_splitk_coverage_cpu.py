"""Adversarial fixtures for the scheduling-independent coverage contract v1.

Every negative case must be rejected. A legitimate alternative co-batching or
forward count must be accepted only when all required invariants hold.
"""
import collections
import itertools
import json
import tempfile
import unittest
from pathlib import Path

import torch

from splitk_coverage import CONTRACT_VERSION, evaluate, reference_facts
from splitk_model_equality import load_seals, sealed_digest

HERE = Path(__file__).resolve().parent
MANIFEST = Path('/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-recovery-20261027/handover-kilo-20261105/EVIDENCE-MANIFEST.sha256')
GOLDEN_STAGE = Path('/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-recovery-20261027/fast-correct-dspark-20261104/kernel-kerneltargetref28-T/stages/stage-L0-layer_output-b25.pt')
LAYERS = list(range(43))
POSITIONS = [(13, 4147), (14, 554), (16, 915)]
C1_PHASES = ('PrimesC1R0', 'PrimesC1R1')
C4_PHASES = ('PrimesC4R0', 'PrimesC4R1')
OLD_WITHIN = 27
OLD_SIMULTANEOUS = 516


def identity(layer, idx, rank=0):
    position, token = POSITIONS[idx]
    return (rank, layer, 'layer_output', position, token, 'sha-%d-%d' % (layer, idx))


def value(layer, idx):
    return torch.tensor([layer * 10 + idx, 7], dtype=torch.int32)


def build_run(c4_group=None, drop_phases=(), drop_layers=(), drop_keys=(), extra_keys=(),
              corrupt=(), rank=0, concurrency=False, group_requests_same=False,
              no_group_keys=(), duplicate_packet=False, corrupt_member=()):
    """Synthesize one retained-capture run with the golden row shape (30/layer)."""
    groups = dict(c4_group or {'PrimesC4R0': 3, 'PrimesC4R1': 3})
    counter = itertools.count(1)
    records = []

    def emit(layer, idx, phase, bseq, nreq, rid, val):
        records.append(dict(key=identity(layer, idx, rank), phase=phase, batch_sequence=bseq,
                            requests_in_batch=nreq, request_id=rid,
                            packet='p-%d' % bseq, value=val))

    for layer in LAYERS:
        if layer in drop_layers:
            continue
        for idx in (0, 1, 2):
            if (layer, idx) in drop_keys:
                continue
            val = value(layer, idx)
            if (layer, idx) in corrupt:
                val = val + 1
            for phase in C1_PHASES + C4_PHASES:
                if phase in drop_phases:
                    continue
                if phase in C1_PHASES:
                    emit(layer, idx, phase, next(counter), 1, 'r-%d' % next(counter), val)
                    continue
                group = groups[phase]
                if (layer, idx) in no_group_keys:
                    group = 1
                if concurrency:
                    nreq = 1
                else:
                    nreq = 1 if group <= 1 else 4
                emit(layer, idx, phase, next(counter), nreq, 'r-%d' % next(counter), val)
                if group > 1:
                    bseq = next(counter)
                    for k in range(group):
                        rid = 'g-%d' % bseq if group_requests_same else 'g-%d-%d' % (bseq, k)
                        member = val + 1 if (k == 1 and (layer, idx) in corrupt_member) else val
                        emit(layer, idx, phase, bseq, 1 if concurrency else 4, rid, member)
                for k in range(4 - 1 - max(group, 1)):
                    emit(layer, idx, phase, next(counter), 1, 'r-%d' % next(counter), val)
    for layer, idx, rank_ in extra_keys:
        extra_key = (rank_, layer, 'layer_output', 999, 12345, 'extra')
        records.append(dict(key=extra_key, phase='PrimesC4R0', batch_sequence=next(counter),
                            requests_in_batch=4, request_id='r-%d' % next(counter),
                            packet='extra-%d' % layer, value=value(layer, idx)))
    if duplicate_packet:
        records.append(dict(records[0]))
    return records


def within_counts(records):
    counts = collections.Counter()
    for record in records:
        if 'C1R0' not in record['phase']:
            counts[record['key'][1]] += 1
    return counts


def run(candidate, reference=None, mismatches=(), old_within=None):
    reference = reference if reference is not None else reference_facts(build_run())
    return evaluate(candidate, reference, list(mismatches), within_counts(candidate),
                    old_within if old_within is not None else {layer: OLD_WITHIN for layer in LAYERS},
                    OLD_SIMULTANEOUS)


class CoverageContract(unittest.TestCase):
    def assertFails(self, result, invariant):
        self.assertFalse(result['passed'], result)
        self.assertFalse(result['invariants'][invariant], result)

    def test_01_complete_valid_coverage(self):
        result = run(build_run())
        self.assertTrue(result['passed'], result)
        self.assertTrue(all(result['invariants'].values()))
        self.assertEqual(result['contract'], CONTRACT_VERSION)
        self.assertEqual(result['within_forward_comparisons'], 516)
        self.assertTrue(result['concurrency_floor_met'])

    def test_02_c1_only_execution_rejected(self):
        self.assertFails(run(build_run(drop_phases=C4_PHASES)), 'D_both_concurrency_paths')

    def test_03_clients_submitted_but_not_concurrent_rejected(self):
        self.assertFails(run(build_run(concurrency=True)), 'E_real_concurrency')

    def test_04_missing_tp_rank_rejected(self):
        self.assertFails(run(build_run(rank=1)), 'A_identity_complete')

    def test_05_missing_layer_rejected(self):
        self.assertFails(run(build_run(drop_layers=(7,))), 'A_identity_complete')

    def test_06_missing_checkpoint_identity_rejected(self):
        self.assertFails(run(build_run(drop_keys=((7, 1),))), 'A_identity_complete')

    def test_07_duplicate_identity_hiding_missing_identity_rejected(self):
        # drop (7,1) and duplicate (7,0) rows; the identity set is still short.
        candidate = build_run(drop_keys=((7, 1),))
        candidate.extend([dict(r) for r in candidate if r['key'][1] == 7 and r['key'][3] == 13])
        result = run(candidate)
        self.assertFails(result, 'A_identity_complete')
        self.assertTrue(result['missing_reference_keys'])

    def test_08_unexpected_checkpoint_identity_rejected(self):
        self.assertFails(run(build_run(extra_keys=((0, 0, 0),))), 'A_identity_complete')

    def test_09_incorrect_request_history_association_rejected(self):
        candidate = build_run()
        for record in candidate:
            if record['key'][1] == 3:
                record['key'] = record['key'][:5] + ('tampered',)
        self.assertFails(run(candidate), 'A_identity_complete')

    def test_10_tensor_hash_mismatch_rejected(self):
        self.assertFails(run(build_run(), mismatches=[dict(key=list(identity(2, 0)))]),
                         'B_numerical_equal')

    def test_11_wrong_tensor_bytes_with_reused_metadata_rejected(self):
        self.assertFails(run(build_run(corrupt_member=((2, 0),))), 'F_within_forward_equal')

    def test_12_missing_c4_phase_rejected(self):
        self.assertFails(run(build_run(drop_phases=('PrimesC4R1',))), 'D_both_concurrency_paths')

    def test_13_missing_required_concurrency_category_rejected(self):
        result = run(build_run(c4_group={'PrimesC4R0': 2, 'PrimesC4R1': 2}))
        self.assertFails(result, 'G_concurrency_coverage')
        self.assertNotIn([4, 3], result['observed_categories'])

    def test_14_altered_sealed_reference_rejected(self):
        seals = load_seals(MANIFEST)
        self.assertEqual(sealed_digest(seals, GOLDEN_STAGE),
                         __import__('hashlib').sha256(GOLDEN_STAGE.read_bytes()).hexdigest())
        with tempfile.TemporaryDirectory(dir=HERE / 'build', prefix='seal-') as directory:
            tampered = Path(directory) / GOLDEN_STAGE.name
            tampered.write_bytes(GOLDEN_STAGE.read_bytes() + b'x')
            with self.assertRaisesRegex(RuntimeError, 'Unsealed or changed ref28 evidence'):
                sealed_digest(seals, tampered)

    def test_15_incomplete_scheduler_evidence_rejected(self):
        candidate = build_run()
        for record in candidate:
            record['requests_in_batch'] = 0
        self.assertFails(run(candidate), 'E_real_concurrency')

    def test_16_missing_concurrency_floor_kept_as_diagnostic(self):
        # c0e-like co-batching: passes the contract, but reports the lower count.
        result = run(build_run(c4_group={'PrimesC4R0': 2, 'PrimesC4R1': 3}))
        self.assertTrue(result['passed'], result)
        self.assertEqual(result['within_forward_comparisons'], 387)
        self.assertFalse(result['concurrency_floor_met'])

    def test_17_legitimate_alternative_cobatching_accepted(self):
        result = run(build_run(c4_group={'PrimesC4R0': 4, 'PrimesC4R1': 2}))
        self.assertTrue(result['passed'], result)

    def test_18_legitimate_different_forward_counts_accepted(self):
        candidate = build_run(c4_group={'PrimesC4R0': 3, 'PrimesC4R1': 3})
        for record in candidate:
            record['batch_sequence'] += 10000
        self.assertTrue(run(candidate)['passed'])

    def test_19_duplicated_packet_evidence_rejected(self):
        self.assertFails(run(build_run(duplicate_packet=True)), 'I_anti_duplication')

    def test_20_group_members_must_be_distinct_requests(self):
        self.assertFails(run(build_run(group_requests_same=True)), 'F_within_forward_equal')

    def test_21_identity_without_concurrent_sibling_rejected(self):
        self.assertFails(run(build_run(no_group_keys=((5, 0),))), 'G_concurrency_coverage')

    def test_22_missing_reference_layer_count_rejected(self):
        reference = reference_facts(build_run())
        candidate = build_run(drop_keys=((9, 2),))
        result = evaluate(candidate, reference, [], within_counts(candidate),
                          {layer: OLD_WITHIN for layer in LAYERS}, OLD_SIMULTANEOUS)
        self.assertFalse(result['passed'])

    def test_23_reference_facts_are_derived_from_records(self):
        reference = reference_facts(build_run())
        self.assertEqual(len(reference['keys']), 129)
        self.assertEqual(reference['categories'], {(4, 3)})
        self.assertEqual(sorted(reference['phases']),
                         ['PrimesC1R0', 'PrimesC1R1', 'PrimesC4R0', 'PrimesC4R1'])
        self.assertEqual(set(reference['distinct_per_layer'].values()), {3})


if __name__ == '__main__':
    unittest.main()
