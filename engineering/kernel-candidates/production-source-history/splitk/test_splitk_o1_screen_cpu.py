"""CPU-only tests for the O1 GPU screen harness. Never imports torch or a GPU."""
import os
import statistics
import unittest
from unittest.mock import patch

import splitk_o1_screen as screen


class CaseTests(unittest.TestCase):
    def test_cases_are_well_formed_frozen_geometry(self):
        self.assertGreaterEqual(len(screen.CASES), 5)
        for case in screen.CASES:
            for key in ('name', 'm', 'k', 'n', 'e', 'topk', 'block', 'route'):
                self.assertIn(key, case)
            self.assertGreater(case['k'], 256)
            self.assertEqual(case['k'] % 128, 0)
            self.assertIn(case['block'], (1, 2, 4, 8))
            self.assertEqual(case['n'] % 8, 0)
            self.assertGreater(case['m'], 0)
            self.assertGreater(case['topk'], 0)
            self.assertGreater(case['e'], 0)

    def test_case_names_unique(self):
        names = [c['name'] for c in screen.CASES]
        self.assertEqual(len(names), len(set(names)))

    def test_decode_shapes_match_stageb_contract(self):
        by_name = {c['name']: c for c in screen.CASES}
        self.assertEqual((by_name['gate-up-c1']['m'], by_name['gate-up-c1']['k']), (1, 4096))
        self.assertEqual((by_name['down-c1']['k'], by_name['down-c1']['topk']), (2048, 1))
        self.assertEqual(by_name['prefill512']['block'], 8)

    def test_timing_constants_bounded(self):
        self.assertGreater(screen.WARMUP, 0)
        self.assertGreaterEqual(screen.REPEATS, 10)
        self.assertIn(screen.TIMING_DEVICE, (0, 1, 2, 3))


class SummaryTests(unittest.TestCase):
    def test_summary_matches_statistics(self):
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        s = screen.summary(values)
        self.assertEqual(s['n'], 5)
        self.assertEqual(s['median'], statistics.median(values))
        self.assertEqual(s['mean'], statistics.mean(values))
        self.assertEqual(s['p10'], 1.0)
        # floor((n-1)*p) index convention, matching the sealed Stage D harness.
        self.assertEqual(s['p90'], 4.0)


class AdmissionTests(unittest.TestCase):
    def test_main_refuses_without_guarded_admission(self):
        env = {k: v for k, v in os.environ.items()
               if k not in ('SPLITK_GPU_ADMITTED', 'CAMPAIGN_OWNED_RUNNER')}
        with patch.dict(os.environ, env, clear=True):
            with self.assertRaises(RuntimeError):
                screen.main()

    def test_main_refuses_without_selector_flags(self):
        env = dict(os.environ, SPLITK_GPU_ADMITTED='1', CAMPAIGN_OWNED_RUNNER='1')
        for key in ('VLLM_DSV4_MOE_DETERMINISTIC_SPLITK', 'VLLM_DSV4_MOE_DETERMINISTIC_KCHUNK',
                    'DSV4_SPLITK_O1_WORKSPACE_REUSE'):
            env.pop(key, None)
        with patch.dict(os.environ, env, clear=True):
            with self.assertRaises(RuntimeError):
                screen.main()


class ImportSafetyTests(unittest.TestCase):
    def test_module_import_performs_no_torch_import(self):
        import sys
        self.assertNotIn('torch', sys.modules)


if __name__ == '__main__':
    unittest.main()
