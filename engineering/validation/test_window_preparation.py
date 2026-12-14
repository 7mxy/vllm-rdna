"""CPU tests of owned-unit restoration checks and procedure transformations."""
import unittest

from prepare_prefix_window import ARM, render_harness
from window_restore import validate_unit


class WindowPreparationTests(unittest.TestCase):
    def test_restoration_never_accepts_unrelated_unit(self):
        self.assertTrue(validate_unit('v41-arm-test.service', 'dsv41-p1-window-001.service', 'dsv41-p1-window-001.service'))
        self.assertFalse(validate_unit('another-owner.service', 'dsv41-p1-window-001.service', 'dsv41-p1-window-001.service'))
        self.assertFalse(validate_unit('v41-arm-test.service', 'other-window.service', 'dsv41-p1-window-001.service'))

    def test_changed_harness_anchor_fails_before_any_runtime_action(self):
        with self.assertRaises(ValueError):
            render_harness('#!/bin/bash\necho changed\n', '/tmp/kilo/unused-window')

    def test_real_procedure_copy_preserves_restore_and_uses_owned_logs_and_limits(self):
        source = (ARM/'window_tune.sh').read_text()
        candidate = render_harness(source, '/tmp/kilo/unused-window')
        self.assertIn('trap restore EXIT', candidate)
        self.assertNotIn('$A/out/serve.log', candidate)
        self.assertIn('MODEL_LOG=/tmp/kilo/unused-window/candidate-serve.log', candidate)
        self.assertIn('--property=LimitFSIZE=infinity --property=LimitMEMLOCK=infinity', candidate)
        self.assertIn('/prod/cand3_shm_precheck.sh || exit 8', candidate)
        self.assertIn('268435456', candidate)
        self.assertNotIn('for f in /dev/shm/kp-v41-epool-*', candidate)
        self.assertIn('[[ "$f" =~ -${OWN_SERVER_PID}(-|$) ]]', candidate)
        self.assertIn('another GPU owner remains; refuse cleanup/start', candidate)


if __name__ == '__main__':
    unittest.main()
