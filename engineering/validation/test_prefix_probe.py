"""CPU tests for fail-closed cache-state and exact reference comparison."""
import unittest
import json
from pathlib import Path

from prefix_probe import assess_cases, common_prefix, comparison, fingerprint, prefix_enabled


class PrefixProbeTests(unittest.TestCase):
    def test_unknown_cache_state_is_not_assumed_disabled(self):
        with self.assertRaises(RuntimeError):
            prefix_enabled({})
        self.assertFalse(prefix_enabled({'vllm:cache_config_info{enable_prefix_caching="False"}': 1}))
        self.assertTrue(prefix_enabled({'vllm:cache_config_info{enable_prefix_caching="True"}': 1}))

    def test_missing_logprobs_or_ids_cannot_pass_numeric_gate(self):
        with self.assertRaises(RuntimeError):
            fingerprint({'token_ids': [1]})

    def test_equal_tokens_do_not_hide_logprob_mismatch(self):
        a = dict(token_ids=[7], logprobs={'token_logprobs': [-.1]})
        b = dict(token_ids=[7], logprobs={'token_logprobs': [-.10001]})
        self.assertEqual(comparison(a, b), dict(token_ids_equal=True, logprobs_equal=False))

    def test_common_prefix_counts_token_ids_not_characters(self):
        self.assertEqual(common_prefix([0, 7, 8, 9], [0, 7, 10]), 2)
        self.assertEqual(common_prefix([0, 7], [0, 7, 8]), 2)

    def test_empty_or_incomplete_comparison_set_cannot_pass(self):
        with self.assertRaises(RuntimeError):
            assess_cases([], True, ['a'])
        with self.assertRaises(RuntimeError):
            assess_cases([dict(case_id='a', requests=[dict(repeat=1), dict(repeat=2)])], True, ['a'])

    def test_cache_on_requires_all_three_checks_per_case(self):
        yes = dict(token_ids_equal=True, logprobs_equal=True)
        case = dict(case_id='a', requests=[dict(repeat=1, versus_cache_off=yes),
            dict(repeat=2, same_boot_repeat=yes, versus_cache_off=yes)])
        self.assertEqual(assess_cases([case], True, ['a']), ('pass', 3))
        case['requests'][1]['versus_cache_off'] = dict(token_ids_equal=True, logprobs_equal=False)
        self.assertEqual(assess_cases([case], True, ['a']), ('fail', 3))

    def test_saved_uncached_control_has_all_four_exact_repeat_comparisons(self):
        reference = json.loads((Path(__file__).parent/'P1-prefix-control-001/result.json').read_text())
        ids = ['words2000-suffix0', 'words2000-suffix1', 'words8000-suffix0', 'words8000-suffix1']
        self.assertEqual(assess_cases(reference['cases'], False, ids), ('pass', 4))


if __name__ == '__main__':
    unittest.main()
