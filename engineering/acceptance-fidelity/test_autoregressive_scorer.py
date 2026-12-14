import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

import autoregressive_scorer as scorer
import torch


class TinyWrapper:
    draft_model = SimpleNamespace(config=SimpleNamespace(mask_token_id=31))

    def _draft_backbone(self, ids, hidden, loss_mask, *, injected_anchors,
                        injected_keep_mask, **kwargs):
        n = injected_anchors.numel()
        return torch.zeros(1, n*6, 1), injected_anchors, injected_keep_mask, n

    def _compute_draft_logits(self, hidden, head, prev, n):
        logits = torch.zeros(1, n*6, 32)
        logits.scatter_(-1, ((prev.reshape(1, -1)+1) % 32).unsqueeze(-1), 10.)
        return logits

    def _greedy_draft_ids(self, logits, hidden, prev):
        return logits.argmax(-1)


class ScorerTests(unittest.TestCase):
    def setUp(self):
        self.ids = torch.tensor([0,1,2,3,8,9,10,11,12,13,14,15])
        self.hidden = [torch.zeros(12, 1)]*4
        self.final = torch.zeros(12, 1)
        self.args = (TinyWrapper(), None, None, self.ids, self.hidden, self.final, 2)

    def test_slot_one_and_multi_anchor_shape(self):
        anchors = torch.arange(2,7)
        tf, lt = scorer.score_teacher_forced(*self.args, anchors=anchors)
        ar, la, pa = scorer.score_autoregressive(*self.args, anchors=anchors)
        self.assertEqual(ar.shape, (5,5))
        self.assertEqual(la.shape, (5,5,32))
        self.assertEqual(pa.shape, (5,5))
        self.assertEqual(pa[:,0].tolist(), (self.ids[anchors]+1).tolist())
        torch.testing.assert_close(tf.int().cumprod(1).sum(1), ar.int().cumprod(1).sum(1))
        result = scorer.analyze_sample('tiny', tf, lt, ar, la, pa)
        self.assertTrue(result['causal_prefix_proposal_agreement'])
        self.assertEqual(result['causal_prefix_max_logit_abs'], 0.)
        self.assertEqual(result['prefix_match_rate'], 1.)
        # A rejected token changes later autoregressive feedback, but cannot
        # retroactively change the already determined contiguous prefix.
        self.assertFalse(torch.equal(lt[0], la[0]))
        self.assertFalse(torch.equal(lt[0].argmax(-1), pa[0]))

    def test_one_anchor(self):
        ar, logits, pred = scorer.score_autoregressive(*self.args, anchors=torch.tensor([2]))
        self.assertEqual(ar.shape, (1,5))
        self.assertEqual(pred[0,0].item(), 3)

    def test_divergence_and_no_divergence(self):
        lt = torch.zeros(2,5,4)
        lt[:,:,1] = 2
        la = lt.clone()
        la[0,2] = torch.tensor([0.,0.,3.,0.])
        corr = torch.zeros(2,5,dtype=torch.bool)
        result = scorer.analyze_sample('tiny', corr, lt, corr, la, la.argmax(-1))
        self.assertEqual(result['first_divergence_slot_1based'], [3, None])
        self.assertEqual(result['first_divergence_slot_dist'], [0.,0.,.5,0.,0.,.5])
        self.assertEqual(len(result['margins_tf'][0]), 5)

    def test_explicit_sample_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'long.safetensors').touch()
            (root/'p00.safetensors').touch()
            self.assertEqual(scorer.select_samples(root,['p00.safetensors']), [root/'p00.safetensors'])
            for names in ([], ['1'], ['../p00.safetensors'], ['missing.safetensors'],
                          ['p00.safetensors']*2):
                with self.assertRaises(ValueError):
                    scorer.select_samples(root,names)

    def test_anchor_and_context_guards(self):
        args = (self.ids,self.hidden,self.final,2)
        self.assertEqual(scorer.bounded_anchors(*args,2,3).tolist(), [2])
        for start,stop in ((1,3),(2,2),(2,8)):
            with self.assertRaises(ValueError):
                scorer.bounded_anchors(*args,start,stop)
        with self.assertRaises(ValueError):
            scorer.bounded_anchors(*args,2,3,max_context=10)
        with self.assertRaises(ValueError):
            scorer.bounded_anchors(*args,2,5,max_anchors=1)


if __name__ == '__main__':
    unittest.main()
