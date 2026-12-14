import ast
import os
from pathlib import Path
import unittest

from runner_overlay import rewrite


class OverlayTest(unittest.TestCase):
    def test_wrong_source_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "source drift"):
            rewrite("pass")

    @unittest.skipUnless(os.environ.get("DFLY2_TEST_RUNNER"), "set DFLY2_TEST_RUNNER for the live fork source")
    def test_real_runner_overlay_with_replay_keeps_trace(self):
        source = Path(os.environ["DFLY2_TEST_RUNNER"]).read_text()
        previous = os.environ.get("DFLY2_REPLAY_DIR")
        os.environ["DFLY2_REPLAY_DIR"] = "/tmp/dfly2-test-replay"
        try:
            rendered = rewrite(source)
        finally:
            if previous is None:
                os.environ.pop("DFLY2_REPLAY_DIR", None)
            else:
                os.environ["DFLY2_REPLAY_DIR"] = previous
        with self.assertRaisesRegex(ValueError, "source drift"):
            rewrite(rendered)
        self.assertIn("trace_target", rendered)
        self.assertIn("self.speculator.begin_target_step()", rendered)
        self.assertIn("self.speculator = init_speculator(", rendered)

    @unittest.skipUnless(os.environ.get("DFLY2_TEST_RUNNER"), "set DFLY2_TEST_RUNNER for the live fork source")
    def test_without_replay_dir_keeps_target_step_hooks_but_no_trace(self):
        source = Path(os.environ["DFLY2_TEST_RUNNER"]).read_text()
        previous = os.environ.pop("DFLY2_REPLAY_DIR", None)
        try:
            rendered = rewrite(source)
        finally:
            if previous is not None:
                os.environ["DFLY2_REPLAY_DIR"] = previous
        self.assertNotIn("trace_target", rendered)
        self.assertIn("self.speculator.begin_target_step()", rendered)
        self.assertIn("self.speculator.end_target_step()", rendered)
        self.assertIn("draft_hidden_states if hasattr(self.speculator, 'begin_target_step')", rendered)

        def methods(text):
            runner = next(n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == "GPUModelRunner")
            return {n.name: ast.dump(n) for n in runner.body if isinstance(n, ast.FunctionDef)}

        old, new = methods(source), methods(rendered)
        expected = {"__init__", "execute_model", "sample_tokens"}
        if os.getenv('DFLY2_PROPOSAL_BUDGET') == '1':
            expected.update(('initialize_kv_cache', 'add_requests'))
        self.assertEqual({key for key in old if old[key] != new[key]}, expected)


if __name__ == "__main__":
    unittest.main()
