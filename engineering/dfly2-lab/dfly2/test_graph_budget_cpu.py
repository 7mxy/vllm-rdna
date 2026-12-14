import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock
import torch
from capture import TargetPickCapture
from runner_overlay import piecewise, step_boundary
from proposal_budget import pick_with_probability, admit


class GraphTest(unittest.TestCase):
    def test_replay_reuses_storage_not_generation(self):
        c = TargetPickCapture(2)
        rows = torch.tensor([0, 1, -1])
        pos = torch.tensor([5, 10, 0])
        buf = torch.zeros((3, 2), dtype=torch.int32)
        def replay(model, inputs):
            if inputs:
                buf.fill_(c.generation)
                c.publish(26, rows, pos, buf)
                for layer in c.layers:
                    c.record_shared(layer, 26, rows, pos, buf)
            return pos
        spec = NS(begin_target_step=c.begin_step, end_target_step=c.end_step, adapter=NS(capture=c))
        runner = NS(speculator=spec, model=None, execute_model_state=True,
                    cudagraph_manager=NS(use_breakable_cg=True, breakable_cg_runner=NS(), run_pw_graph=replay))
        @step_boundary
        def execute_model(self, publish=True):
            return piecewise(self, publish, False)
        piecewise(runner, True, True)
        self.assertEqual(c.generation, 0)
        for generation in (1, 2):  # omitted sample simulates cancellation
            pos.add_(1)
            execute_model(runner)
            buf.zero_()
            picks, found = c.select(28, rows, pos, rows >= 0)
            self.assertEqual(found.tolist(), [True, True, False])
            self.assertEqual(picks[:, 0].tolist(), [generation, generation, -1])
        with self.assertRaisesRegex(RuntimeError, 'missing'):
            execute_model(runner, False)
        self.assertIsNone(c.snapshots)

    def test_distributed_softmax_one_projection(self):
        logits = torch.tensor([[1., 2., 2., 1.], [-1000., -500., 700., 701.]])
        proc = NS(_apply_head=Mock(return_value=logits[:, :2]), soft_cap=None,
                  scale=1., _mask_outside_vocab=Mock())
        head = NS(tp_size=2, shard_indices=NS(org_vocab_start_index=0))
        def gather(x, dim):
            right = logits[:, 2:]
            val, idx = right.max(-1)
            return torch.cat((x, torch.stack((val, idx + 2, right.logsumexp(-1)), -1)), dim)
        ids, p = pick_with_probability(proc, head, logits, gather)
        proc._apply_head.assert_called_once()
        self.assertEqual(ids.tolist(), [1, 3])
        torch.testing.assert_close(p, logits.softmax(-1).amax(-1), atol=3e-5, rtol=0)

    def test_admission_mixed_widths_and_empty(self):
        mgr = Mock()
        batch = NS(req_ids=['b', 'a', 'eos'], idx_mapping=torch.tensor([2, 0, 1]))
        mgr.reallocate_drafts.return_value = (torch.tensor([0, 3, 9, 10]), None, 7, None)
        tokens = torch.arange(15).view(3, 5)
        tokens[-1].fill_(-1)
        self.assertEqual(admit(mgr, batch, torch.ones(3, 5), tokens), [2, 5, 0])
        self.assertEqual(tokens[0].tolist(), [0, 1, -1, -1, -1])
        self.assertEqual(mgr.get_num_tokens.call_args.args[0], {'b': 6, 'a': 6, 'eos': 1})
