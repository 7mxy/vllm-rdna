"""Fail-closed qualification reporting tests.

A PASS must require the runner's recorded experiment status, every required
gate's explicit True verdict, and each gate evidence file. A zero runner exit
code and a successful C2 restoration are never sufficient.
"""
import json
from pathlib import Path
import tempfile
import unittest

from splitk_verdict import qualification_verdict

HERE = Path(__file__).resolve().parent
REVISION = 'unittest'
GATES = ['provenance', 'target_reference', 'prototype_loaded', 'model_byte_equality']


class QualificationVerdict(unittest.TestCase):
    def build(self, directory, status='passed', verdict=None, evidence=GATES, required=GATES):
        root = Path(directory)
        out = root / ('kernel-' + REVISION)
        out.mkdir()
        (root / ('state-' + REVISION + '.json')).write_text(json.dumps(
            {'runs': {'kernel-' + REVISION: {'status': status}}}))
        if required is not None:
            (out / 'experiment.json').write_text(json.dumps({'required_gates': required}))
        if verdict is not None:
            (out / 'verdict.json').write_text(json.dumps(verdict))
        for gate in (evidence or []):
            (out / (gate + '-execution.json')).write_text('{}')
        return root

    def test_all_gates_passed_is_a_pass(self):
        with tempfile.TemporaryDirectory(dir=HERE / 'build', prefix='verdict-') as directory:
            root = self.build(directory, verdict={gate: True for gate in GATES})
            result = qualification_verdict(root, REVISION)
        self.assertTrue(result['passed'])
        self.assertEqual(result['gates'], {gate: True for gate in GATES})

    def test_failed_startup_is_not_a_pass(self):
        with tempfile.TemporaryDirectory(dir=HERE / 'build', prefix='verdict-') as directory:
            root = self.build(directory, status='failed', verdict={'startup': True})
            result = qualification_verdict(root, REVISION)
        self.assertFalse(result['passed'])
        self.assertEqual(result['status'], 'failed')

    def test_missing_verdict_is_not_a_pass(self):
        with tempfile.TemporaryDirectory(dir=HERE / 'build', prefix='verdict-') as directory:
            root = self.build(directory, verdict=None)
            result = qualification_verdict(root, REVISION)
        self.assertFalse(result['passed'])
        self.assertIn('verdict.json missing', result['reason'])

    def test_failed_gate_is_not_a_pass(self):
        with tempfile.TemporaryDirectory(dir=HERE / 'build', prefix='verdict-') as directory:
            verdict = {gate: True for gate in GATES}
            verdict['prototype_loaded'] = False
            root = self.build(directory, verdict=verdict)
            result = qualification_verdict(root, REVISION)
        self.assertFalse(result['passed'])
        self.assertEqual(result['gates'], ['prototype_loaded'])

    def test_absent_gate_evidence_is_not_a_pass(self):
        with tempfile.TemporaryDirectory(dir=HERE / 'build', prefix='verdict-') as directory:
            root = self.build(directory, verdict={gate: True for gate in GATES},
                              evidence=['provenance', 'target_reference', 'prototype_loaded'])
            result = qualification_verdict(root, REVISION)
        self.assertFalse(result['passed'])
        self.assertEqual(result['evidence'], ['model_byte_equality'])

    def test_restoration_after_failed_experiment_is_not_a_pass(self):
        with tempfile.TemporaryDirectory(dir=HERE / 'build', prefix='verdict-') as directory:
            root = self.build(directory, status='failed', verdict={'startup': False})
            result = qualification_verdict(root, REVISION)
            self.assertFalse(result['passed'])
        # c2_restored is deliberately not an input to qualification.
        self.assertNotIn('c2_restored', result)

    def test_missing_runner_state_is_not_a_pass(self):
        with tempfile.TemporaryDirectory(dir=HERE / 'build', prefix='verdict-') as directory:
            result = qualification_verdict(directory, REVISION)
        self.assertFalse(result['passed'])
        self.assertIn('state file missing', result['reason'])

    def test_unrecorded_experiment_is_not_a_pass(self):
        with tempfile.TemporaryDirectory(dir=HERE / 'build', prefix='verdict-') as directory:
            (Path(directory) / ('state-' + REVISION + '.json')).write_text(json.dumps({'runs': {}}))
            result = qualification_verdict(directory, REVISION)
        self.assertFalse(result['passed'])
        self.assertIn('not recorded', result['reason'])

    def test_no_required_gates_is_not_a_pass(self):
        with tempfile.TemporaryDirectory(dir=HERE / 'build', prefix='verdict-') as directory:
            root = self.build(directory, verdict={}, required=None)
            result = qualification_verdict(root, REVISION)
        self.assertFalse(result['passed'])
        self.assertIn('no required gates', result['reason'])


if __name__ == '__main__':
    unittest.main()
