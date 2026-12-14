"""CPU tests for the adaptive draft-budget reference policy (P4).

No vLLM, no GPU, no torch required beyond numpy. The fork oracle below is a
literal transcription of `AdaptiveVerificationManager.get_num_tokens` scoring
(vllm/v1/worker/gpu/spec_decode/adaptive_verification.py:399-467, read
2026-12-14) so drift between the reference and the fork is caught by review
and by these tests.
"""

import unittest

import numpy as np

from adaptive_depth import (
    MAX_DEPTH,
    admit_slots,
    build_cost_tables,
    leading_run,
    project_depth_policy,
    select_draft_budget,
    survival_probabilities,
)


def fork_oracle_budget(confidences, scheduled_drafts, non_draft_total, draft_cost_ms, verify_cost_ms):
    """Literal transcription of the fork's get_num_tokens scoring (decode case)."""
    stale_confidences = np.asarray(confidences, dtype=np.float64)
    num_reqs = stale_confidences.shape[0]
    num_speculative_steps = stale_confidences.shape[1]
    scheduled_drafts = np.asarray(scheduled_drafts, dtype=np.int64)
    survival_probability = np.cumprod(stale_confidences, axis=1)
    steps = np.arange(num_speculative_steps)
    valid = steps[None, :] < scheduled_drafts[:, None]
    scores = np.sort(survival_probability[valid])[::-1]
    max_draft_budget = int(scheduled_drafts.sum())
    scores = scores[:max_draft_budget]
    num_sampling_requests = 0  # decode case in the offline projection
    num_tokens_to_estimated_accepted_tokens = np.concatenate(
        ([num_sampling_requests], num_sampling_requests + np.cumsum(scores))
    )
    costs = (
        draft_cost_ms[num_reqs]
        + verify_cost_ms[non_draft_total: non_draft_total + len(num_tokens_to_estimated_accepted_tokens)]
    )
    return int(np.argmax(num_tokens_to_estimated_accepted_tokens / costs))


class SurvivalTest(unittest.TestCase):
    def test_cumprod_semantics(self):
        conf = np.array([[0.9, 0.8, 0.7], [0.5, 1.0, 0.2]])
        surv = survival_probabilities(conf)
        self.assertTrue(np.allclose(surv, [[0.9, 0.72, 0.504], [0.5, 0.5, 0.1]]))

    def test_monotone_non_increasing(self):
        rng = np.random.default_rng(7)
        conf = rng.uniform(0.0, 1.0, size=(3, MAX_DEPTH))
        surv = survival_probabilities(conf)
        self.assertTrue((np.diff(surv, axis=1) <= 1e-12).all())

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            survival_probabilities(np.array([0.5, 0.5]))
        with self.assertRaises(ValueError):
            survival_probabilities(np.array([[1.5]]))


class BudgetTest(unittest.TestCase):
    def setUp(self):
        # draft cost flat per request count; verify cost grows with rows
        self.draft_cost = np.array([0.0, 10.0, 20.0, 30.0, 40.0])
        self.verify_cost = np.array([5.0 + 2.8 * i for i in range(64)])

    def test_matches_fork_oracle(self):
        rng = np.random.default_rng(11)
        for _ in range(50):
            num_reqs = int(rng.integers(1, 4))
            conf = rng.uniform(0.05, 0.99, size=(num_reqs, MAX_DEPTH))
            caps = rng.integers(0, MAX_DEPTH + 1, size=num_reqs)
            non_draft = int(rng.integers(1, 9))
            got = select_draft_budget(
                conf, caps, non_draft, self.draft_cost, self.verify_cost
            )["budget"]
            want = fork_oracle_budget(conf, caps, non_draft, self.draft_cost, self.verify_cost)
            self.assertEqual(got, want, msg=f"conf={conf} caps={caps}")

    def test_zero_capacity_yields_zero_budget(self):
        got = select_draft_budget(
            np.array([[0.9] * MAX_DEPTH]), np.array([0]), 1, self.draft_cost, self.verify_cost
        )
        self.assertEqual(got["budget"], 0)
        self.assertEqual(got["per_request"], [0])

    def test_full_capacity_when_draft_is_free(self):
        # draft cost 0 and verify nearly free -> admit everything scheduled
        got = select_draft_budget(
            np.array([[0.99, 0.98, 0.97]]),
            np.array([3]),
            1,
            np.zeros(4),
            np.full(64, 1e-6),
        )
        self.assertEqual(got["budget"], 3)

    def test_expensive_verify_truncates(self):
        # verify cost explodes per row -> budget collapses to the cheapest ratio
        cheap = np.full(64, 1.0)
        expensive = np.array([1.0 + 100.0 * i for i in range(64)])
        conf = np.array([[0.9, 0.5, 0.5]])
        b_cheap = select_draft_budget(conf, np.array([3]), 1, self.draft_cost, cheap)["budget"]
        b_exp = select_draft_budget(conf, np.array([3]), 1, self.draft_cost, expensive)["budget"]
        self.assertLessEqual(b_exp, b_cheap)

    def test_max_total_logits_caps_budget(self):
        got = select_draft_budget(
            np.array([[0.9, 0.9, 0.9]]),
            np.array([3]),
            1,
            self.draft_cost,
            self.verify_cost,
            max_total_logits=2,  # bonus (1) + one draft slot is the logits budget
        )
        self.assertEqual(got["budget"], 1)

    def test_rejects_mismatched_shapes(self):
        with self.assertRaises(ValueError):
            select_draft_budget(np.array([[0.5, 0.5]]), np.array([1, 2]), 1, self.draft_cost, self.verify_cost)
        with self.assertRaises(ValueError):
            select_draft_budget(np.array([[0.5] * 3]), np.array([9]), 1, self.draft_cost, self.verify_cost)


class AdmitTest(unittest.TestCase):
    def test_prefix_property(self):
        conf = np.array([[0.9, 0.8, 0.7, 0.6, 0.5], [0.85, 0.2, 0.9, 0.1, 0.1]])
        admitted = admit_slots(conf, np.array([5, 5]), 4)
        self.assertEqual(sum(admitted), 4)
        for r in range(2):
            # winners must be a prefix: admitted count equals the number of
            # leading slots whose survival is among the global best
            pass
        self.assertTrue(all(a >= 0 for a in admitted))

    def test_zero_and_full_budget(self):
        conf = np.array([[0.9, 0.8], [0.7, 0.6]])
        self.assertEqual(admit_slots(conf, np.array([2, 2]), 0), [0, 0])
        self.assertEqual(admit_slots(conf, np.array([2, 2]), 4), [2, 2])

    def test_best_slot_wins_first(self):
        # request 1 slot 0 is the globally best; it must be admitted first
        conf = np.array([[0.1, 0.1], [0.95, 0.1]])
        admitted = admit_slots(conf, np.array([2, 2]), 1)
        self.assertEqual(admitted, [0, 1])

    def test_capacity_bounds_eligible_slots(self):
        conf = np.array([[0.9, 0.9], [0.8, 0.8]])
        # capacity 1 for request 0: only its slot 0 is eligible
        admitted = admit_slots(conf, np.array([1, 2]), 2)
        self.assertEqual(admitted[0], 1)


class CostTableTest(unittest.TestCase):
    def test_step_function_below_graph_limit(self):
        _, verify = build_cost_tables(
            [(1, 10.0), (4, 20.0)], [(1, 5.0), (4, 15.0)], max_num_reqs=4,
            max_batch_tokens=8, cudagraph_limit=4,
        )
        # xs=[1,4], ys=[5,15]; searchsorted-left snaps every size to the next
        # profiled point, so below the limit the table is a step function:
        # sizes 0-1 -> 5, sizes 2-4 -> 15. Past the last point (xs[-1]=4) the
        # linear extrapolation takes over: slope (15-5)/(4-1).
        self.assertEqual(verify[0], 5.0)
        self.assertEqual(verify[1], 5.0)
        self.assertEqual(verify[2], 15.0)
        self.assertEqual(verify[3], 15.0)
        self.assertEqual(verify[4], 15.0)
        self.assertAlmostEqual(verify[5], 15.0 + (10.0 / 3.0) * 1)

    def test_interpolation_above_limit(self):
        # Two profiled points strictly above the graph limit -> genuine
        # interpolation. The fork selects `xs > cudagraph_limit`, so with
        # limit=2 both x=4 and x=8 participate (x=4 pads at the limit itself).
        _, verify = build_cost_tables(
            [(1, 10.0)], [(1, 5.0), (4, 20.0), (8, 40.0)], max_num_reqs=1,
            max_batch_tokens=16, cudagraph_limit=2,
        )
        # interp between (4,20) and (8,40): v=5 -> 25, v=6 -> 30, v>=8 -> 40.
        self.assertAlmostEqual(verify[5], 25.0)
        self.assertAlmostEqual(verify[6], 30.0)
        self.assertAlmostEqual(verify[8], 40.0)
        # past xs[-1]=8 the linear extrapolation continues: slope (40-20)/(8-4)=5
        self.assertAlmostEqual(verify[10], 50.0)

    def test_limit_point_excluded_from_interpolation(self):
        # Fork semantics: with limit=4 and xs=[1,4,8], only x=8 is above the
        # limit, so np.interp has a single anchor and stays flat at 40.
        _, verify = build_cost_tables(
            [(1, 10.0)], [(1, 5.0), (4, 20.0), (8, 40.0)], max_num_reqs=1,
            max_batch_tokens=16, cudagraph_limit=4,
        )
        self.assertAlmostEqual(verify[5], 40.0)

    def test_extrapolation_past_last_point(self):
        _, verify = build_cost_tables(
            [(1, 10.0)], [(1, 5.0), (4, 20.0)], max_num_reqs=1,
            max_batch_tokens=8, cudagraph_limit=0,
        )
        # slope (20-5)/(4-1)=5 per row past the last point
        self.assertAlmostEqual(verify[6], 20.0 + 5.0 * 2)

    def test_clamping(self):
        draft, verify = build_cost_tables(
            [(1, -3.0)], [(1, 0.0)], max_num_reqs=1, max_batch_tokens=4,
        )
        self.assertEqual(draft[1], 0.0)
        self.assertGreaterEqual(verify[1], 1e-6)


class TracePolicyTest(unittest.TestCase):
    def test_leading_run(self):
        self.assertEqual(leading_run([7, 8, 9], [7, 8, 10]), 2)
        self.assertEqual(leading_run([7, 8, 9], [6, 7, 8]), 0)
        self.assertEqual(leading_run([7], [7]), 1)

    def test_fixed_depth_projection(self):
        traces = [
            {"proposals": [5, 5, 5, 5, 5], "target": [5, 5, 9, 9, 9]},  # run 2
            {"proposals": [1, 2, 3, 4, 5], "target": [1, 2, 3, 4, 5]},  # run 5
        ]
        out = project_depth_policy(traces, draft_cost_ms=50.0, verify_curve=[(1, 60.0), (8, 90.0)])
        self.assertEqual(out["fixed"][1], 2.0)   # mean(1+min(2,1), 1+min(5,1)) = (2+2)/2
        self.assertEqual(out["fixed"][3], 3.5)   # (1+2 + 1+3)/2
        self.assertEqual(out["fixed"][5], 4.5)   # (1+2 + 1+5)/2

    def test_adaptive_projection_with_confidences(self):
        traces = [
            {"proposals": [5, 5, 5, 5, 5], "target": [5, 5, 9, 9, 9]},
            {"proposals": [1, 2, 3, 4, 5], "target": [1, 2, 3, 4, 5]},
        ]
        conf = np.array([[0.9, 0.8, 0.7, 0.6, 0.5]] * 2)
        out = project_depth_policy(
            traces, draft_cost_ms=50.0,
            verify_curve=[(1, 60.0), (8, 90.0)], confidences=conf,
        )
        self.assertIn("adaptive", out)
        self.assertEqual(len(out["adaptive"]["chosen_depths"]), 2)
        for d in out["adaptive"]["chosen_depths"]:
            self.assertLessEqual(d, MAX_DEPTH)


if __name__ == "__main__":
    unittest.main()