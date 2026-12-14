import unittest
import torch
from anchor_selection import compare_policies, simulate_greedy
from controlled_replay import prefix, difference


class ReplayTests(unittest.TestCase):
    def test_prefix_not_independent_hits(self):
        self.assertEqual(prefix([1, 9, 3], [1, 2, 3]), 1)
        self.assertEqual(prefix([1, 2], [1, 2]), 2)
        with self.assertRaises(ValueError):
            prefix([1], [1, 2])

    def test_selection_changes_only_anchors(self):
        result = compare_policies([14,15,16,17], [[1,1],[0,0],[0,0],[1,1]])
        self.assertEqual(result['sequential_anchors'], [14,17])
        self.assertEqual(result['all_eligible_mean_emitted_length'], 2.)
        self.assertEqual(result['sequential_mean_emitted_length'], 3.)

    def test_reject_incomplete_anchor_coverage(self):
        with self.assertRaises(ValueError):
            compare_policies([14,16], [[1],[0]])

    def test_boundary_error(self):
        result = difference(torch.tensor([1.]), torch.tensor([1.25]))
        self.assertEqual(result['max_abs'], .25)
        self.assertEqual(result['rms'], .25)

    def test_live_progression_and_limit(self):
        ids = list(range(12))
        rows = {a:[True]*min(5,11-a) for a in range(2,11)}
        result = simulate_greedy(ids,2,rows,depth=3,max_new_tokens=8,ignore_eos=True)
        self.assertEqual(result['visited_anchors'], [2,6])
        self.assertEqual(result['emitted_token_ids'], list(range(2,10)))
        self.assertEqual(result['accepted_draft_tokens'], 6)
        self.assertEqual(result['target_tokens'], 2)  # prefill + first bonus; final bonus clipped
        self.assertEqual(result['iteration_count'], 2)

    def test_eos_during_accepted_prefix(self):
        rows = {a:[True]*5 for a in range(2,8)}
        result = simulate_greedy(list(range(12)),2,rows,depth=5,max_new_tokens=10,eos_token_ids=[4])
        self.assertEqual(result['emitted_token_ids'], [2,3,4])
        self.assertEqual(result['accepted_draft_tokens'], 2)
        self.assertEqual(result['target_tokens'], 1)
        self.assertEqual(result['stop_reason'], 'eos')

    def test_zero_acceptance_bonus_and_missing_tail(self):
        rows = {a:[False]*5 for a in range(2,7)}
        result = simulate_greedy(list(range(8)),2,rows,depth=1,max_new_tokens=6,ignore_eos=True)
        self.assertEqual(result['visited_anchors'], [2,3,4,5,6])
        self.assertEqual(result['accepted_draft_tokens'], 0)
        self.assertEqual(result['emitted_tokens'], 6)
        with self.assertRaises(ValueError):
            simulate_greedy(list(range(8)),2,{2:[False]},depth=1,max_new_tokens=6)

    def test_prefill_eos_and_zero_budget(self):
        result = simulate_greedy(list(range(8)),2,{},depth=1,max_new_tokens=6,eos_token_ids=[2])
        self.assertEqual(result['emitted_token_ids'], [2])
        self.assertEqual(result['iteration_count'], 0)
        self.assertEqual(result['stop_reason'], 'eos')
        result = simulate_greedy(list(range(8)),2,{},depth=1,max_new_tokens=0)
        self.assertEqual(result['emitted_tokens'], 0)
        self.assertEqual(result['iteration_count'], 0)

    def test_eos_on_additional_target_token(self):
        result = simulate_greedy(list(range(8)),2,{2:[False]},depth=1,max_new_tokens=6,eos_token_ids=[3])
        self.assertEqual(result['emitted_token_ids'], [2,3])
        self.assertEqual(result['accepted_draft_tokens'], 0)
        self.assertEqual(result['target_tokens'], 2)
        self.assertEqual(result['stop_reason'], 'eos')

    def test_exhaustive_fixed_continuation_accounting(self):
        # Thousands of prefix/limit/depth combinations: a correct verifier must
        # always reproduce exactly the fixed greedy continuation, whatever the
        # pattern of draft failures. This also exercises truncated tail rows.
        ids = list(range(10))
        for pattern in range(64):
            rows = {a:[bool(pattern & (1 << ((a+k) % 6)))
                       for k in range(min(5,9-a))] for a in range(2,9)}
            for depth in (1,3,5):
                for limit in range(1,9):
                    for ignore_eos in (True,False):
                        result = simulate_greedy(ids,2,rows,depth=depth,
                            max_new_tokens=limit,eos_token_ids=[5],ignore_eos=ignore_eos)
                        expected = ids[2:2+limit]
                        if not ignore_eos and 5 in expected:
                            expected = expected[:expected.index(5)+1]
                        self.assertEqual(result['emitted_token_ids'],expected)
                        self.assertEqual(result['accepted_draft_tokens']+result['target_tokens'],len(expected))
                        self.assertEqual(result['iteration_count'],len(result['visited_anchors']))
                        self.assertEqual(sum(x['emitted_tokens'] for x in result['iterations'])+1,len(expected))
                        self.assertEqual(result['visited_anchors'],sorted(set(result['visited_anchors'])))


if __name__ == '__main__':
    unittest.main()
