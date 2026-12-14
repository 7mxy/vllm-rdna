"""CPU-only regression gates for preservation of the recovery launcher."""
import ast
import hashlib
import unittest

from prepare_recovery_guard import HANDOFF, EXPECTED_TEMPLATE_SHA, derive
from shutdown_window import require_window, guarded_wrapper, EXPECTED_SHUTDOWN
from shutdown_window import require_current_window, current_guarded_wrapper


class RecoveryGuardTests(unittest.TestCase):
    def test_template_identity(self):
        self.assertEqual(hashlib.sha256((HANDOFF / 'wrapper-long.py').read_bytes()).hexdigest(),
                         EXPECTED_TEMPLATE_SHA)

    def test_only_deadline_budget_and_authorization_change(self):
        source = (HANDOFF / 'wrapper-long.py').read_text()
        changed = derive(source, 1800)
        before, after = ast.parse(source), ast.parse(changed)
        old_functions = {n.name: n for n in before.body if isinstance(n, ast.FunctionDef)}
        new_functions = {n.name: n for n in after.body if isinstance(n, ast.FunctionDef)}
        for name in old_functions.keys() - {'preflight', 'main'}:
            self.assertEqual(ast.dump(old_functions[name]), ast.dump(new_functions[name]), name)
        # No absolute clock gate remains; all other preflight checks are exact.
        old_functions['preflight'].body.pop(1)
        self.assertEqual(ast.dump(old_functions['preflight']), ast.dump(new_functions['preflight']))
        self.assertIn('runner.wait(timeout=1860)', changed)
        self.assertIn('finally:\n            if stop_attempted:', changed)
        self.assertIn("out.mkdir()", changed)
        self.assertIn("open('xb')", changed)
        self.assertNotIn('1793811075', changed)

    def test_template_drift_fails_closed(self):
        with self.assertRaises(ValueError):
            derive('unreviewed launcher', 1800)

    def test_shutdown_admission_preserves_authoritative_earlier_deadline(self):
        source='USEC='+str(int(EXPECTED_SHUTDOWN*1e6))+'\nMODE=poweroff\n'
        self.assertEqual(require_window(1500,now=EXPECTED_SHUTDOWN-10000,source=source)['worst_case_seconds'],3840)
        with self.assertRaises(RuntimeError):
            require_window(1500,now=EXPECTED_SHUTDOWN-3600,source=source)
        earlier='USEC='+str(int((EXPECTED_SHUTDOWN-7200)*1e6))
        with self.assertRaises(RuntimeError):
            require_window(1500,now=EXPECTED_SHUTDOWN-10000,source=earlier)
        with self.assertRaises((ValueError,KeyError)):
            require_window(1500,now=0,source='unknown')

    def test_shutdown_wrapper_changes_only_blanket_stop_check(self):
        source=derive((HANDOFF/'wrapper-long.py').read_text(),1500)
        changed=guarded_wrapper(source,1500)
        self.assertIn('require_window(1500,unit_seconds=None)',changed)
        for fragment in ('C2 identity/state changed','Unrelated experimental ownership',
                         'C2 requests did not drain','restore(result)','free_lock()'):
            self.assertIn(fragment,changed)

    def test_explicit_systemd_bounds_include_stop_and_restoration_margin(self):
        source='USEC='+str(int(EXPECTED_SHUTDOWN*1e6))
        admitted=require_window(600,unit_seconds=1200,now=EXPECTED_SHUTDOWN-6000,source=source)
        self.assertEqual(admitted['worst_case_seconds'],1680)
        with self.assertRaises(RuntimeError):
            require_window(600,unit_seconds=1200,now=EXPECTED_SHUTDOWN-3400,source=source)
        with self.assertRaises(ValueError):
            require_window(600,unit_seconds=900,now=0,source=source)

    def test_fresh_window_absent_schedule_and_future_deadline(self):
        result = require_current_window(600, unit_seconds=1200, now=10000, source='')
        self.assertIsNone(result['shutdown_utc_epoch'])
        self.assertEqual(result['worst_case_seconds'], 1680)
        schedule = 'USEC=20000000000\nMODE=poweroff\n'
        self.assertEqual(require_current_window(600, unit_seconds=1200,
                         now=10000, source=schedule)['cutoff_epoch'], 18200)
        with self.assertRaises(RuntimeError):
            require_current_window(600, unit_seconds=1200, now=17000, source=schedule)
        with self.assertRaises(RuntimeError):
            require_current_window(600, unit_seconds=1200, now=21000, source=schedule)
        for source in ('unknown', 'USEC=invalid'):
            with self.assertRaises((KeyError, ValueError)):
                require_current_window(600, unit_seconds=1200, source=source)
        with self.assertRaises(ValueError):
            require_current_window(600, unit_seconds=900, source='')

    def test_current_wrapper_preserves_recovery_and_ownership(self):
        source = derive((HANDOFF/'wrapper-long.py').read_text(), 600)
        changed = current_guarded_wrapper(source, 600, 1200)
        self.assertIn('require_current_window(600,unit_seconds=1200)', changed)
        before, after = ast.parse(source), ast.parse(changed)
        original = {n.name: n for n in before.body if isinstance(n, ast.FunctionDef)}
        updated = {n.name: n for n in after.body if isinstance(n, ast.FunctionDef)}
        for name in original.keys() - {'preflight'}:
            self.assertEqual(ast.dump(original[name]), ast.dump(updated[name]), name)


if __name__ == '__main__':
    unittest.main()
