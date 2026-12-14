"""CPU tests for per-request DFly2 early termination in the serial slot loop.

No GPU, no vLLM, no AngelSpec training imports. The real ``DFly2Core`` is
exercised with a tiny backbone and a scripted probability head.
"""

import unittest
from types import SimpleNamespace

import torch
from torch import nn

from draft_core import DFly2Core

VOCAB = 32
HIDDEN = 8


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = (None,)
        self.embed_tokens = nn.Embedding(VOCAB, HIDDEN)

    def mtp_fusion(self, noise, hidden, block_size):
        return (noise + hidden).unsqueeze(2).expand(-1, 1, block_size, HIDDEN)

    def forward(self, *, noise_embedding, draft_position_ids, **kwargs):
        return noise_embedding + draft_position_ids[..., None].to(noise_embedding.dtype) / 40

    def hidden_correction(self, hidden, prev_embedding, context=None):
        return hidden + prev_embedding * 0.0


class ScriptedHead:
    """Returns scripted (token, prob) per slot, one row per batch element."""

    def __init__(self, probs_by_slot, tokens_by_slot=None):
        self.probs = probs_by_slot
        self.tokens = tokens_by_slot
        self.calls = []

    def __call__(self, row):
        slot = len(self.calls)
        self.calls.append(slot + 1)
        batch = row.shape[0]
        if self.tokens is not None:
            token = self.tokens[slot].to(torch.long)
        else:
            token = torch.arange(batch, dtype=torch.long) + 2
        return token, self.probs[slot].to(torch.float32)


def layers(batch=3):
    return [SimpleNamespace(latent=None, keys=None, correction_keys=None)]


class EarlyTermTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.bonus = torch.tensor([3, 7, -1])
        self.anchors = torch.tensor([5, 9, -1])
        self.active = self.bonus >= 0
        self.hidden = torch.randn(3, HIDDEN)

    def _core(self, head):
        return DFly2Core(TinyBackbone(), pick_tokens=head, mask_token_id=VOCAB - 1)

    def _run(self, core, confidence=None, **kwargs):
        return core(self.bonus, self.anchors, self.active, self.hidden, layers(),
                    depth=kwargs.pop('depth', 5), confidence=confidence, **kwargs)

    def test_fixed_depth_unchanged_without_threshold(self):
        head = ScriptedHead([torch.full((3,), 0.01)] * 5)
        conf = torch.zeros(3, 5)
        out = self._run(self._core(head), confidence=conf)
        self.assertEqual(head.calls, [1, 2, 3, 4, 5])
        self.assertEqual(out.shape, (3, 5))
        self.assertTrue((conf[self.active] > 0).all())
        self.assertTrue((conf[~self.active] == 0).all())

    def test_threshold_without_confidence_is_fixed_depth(self):
        head = ScriptedHead([torch.full((3,), 0.01)] * 5)
        out = self._run(self._core(head), confidence=None, early_term_threshold=0.9)
        self.assertEqual(head.calls, [1, 2, 3, 4, 5])
        self.assertEqual(out.shape, (3, 5))

    def test_one_low_confidence_request_does_not_stop_the_other(self):
        # Request 0 drops after slot 1; request 1 stays above 0.9 through slot 4.
        probs = [
            torch.tensor([0.05, 0.99, 0.0]),
            torch.tensor([0.05, 0.99, 0.0]),
            torch.tensor([0.05, 0.99, 0.0]),
            torch.tensor([0.05, 0.99, 0.0]),
            torch.tensor([0.05, 0.99, 0.0]),
        ]
        head = ScriptedHead(probs)
        conf = torch.zeros(3, 5)
        out = self._run(self._core(head), confidence=conf, early_term_threshold=0.9)
        # Request 1 keeps the loop alive for all five slots.
        self.assertEqual(head.calls, [1, 2, 3, 4, 5])
        self.assertTrue((out[0, 1:] == -1).all())          # request 0 stopped
        self.assertTrue((out[1] >= 0).all())               # request 1 continued
        self.assertTrue((conf[0, 1:] == 0).all())           # no confidence past stop
        self.assertTrue((conf[1] > 0).all())
        self.assertTrue((out[2] == -1).all())               # inactive row

    def test_all_requests_stop_after_first_slot(self):
        head = ScriptedHead([torch.full((3,), 0.05)] * 5)
        conf = torch.zeros(3, 5)
        out = self._run(self._core(head), confidence=conf, early_term_threshold=0.9)
        self.assertEqual(head.calls, [1])
        self.assertTrue((out[:, 1:] == -1).all())
        self.assertTrue((conf[:, 1:] == 0).all())

    def test_prefix_bitwise_identical_to_full_run(self):
        probs = [torch.full((3,), 0.99)] * 5
        full_head = ScriptedHead([p.clone() for p in probs])
        full_conf = torch.zeros(3, 5)
        full = self._run(self._core(full_head), confidence=full_conf)
        early_head = ScriptedHead([p.clone() for p in probs])
        early_conf = torch.zeros(3, 5)
        got = self._run(self._core(early_head), confidence=early_conf,
                        early_term_threshold=0.5)
        self.assertEqual(early_head.calls, [1, 2, 3, 4, 5])
        torch.testing.assert_close(got, full, rtol=0, atol=0)
        torch.testing.assert_close(early_conf, full_conf, rtol=0, atol=0)

    def test_partial_stop_prefix_matches_full_run(self):
        probs = [
            torch.tensor([0.99, 0.99, 0.0]),
            torch.tensor([0.01, 0.99, 0.0]),
            torch.tensor([0.01, 0.99, 0.0]),
            torch.tensor([0.01, 0.99, 0.0]),
            torch.tensor([0.01, 0.99, 0.0]),
        ]
        full_head = ScriptedHead([p.clone() for p in probs])
        full = self._run(self._core(full_head), confidence=torch.zeros(3, 5))
        early_head = ScriptedHead([p.clone() for p in probs])
        got = self._run(self._core(early_head), confidence=torch.zeros(3, 5),
                        early_term_threshold=0.9)
        torch.testing.assert_close(got[:2, :2], full[:2, :2], rtol=0, atol=0)
        self.assertTrue((got[0, 2:] == -1).all())
        self.assertTrue((got[1, 2:] >= 0).all())

    def test_inactive_rows_never_trigger_or_participate(self):
        probs = [torch.tensor([0.99, 0.99, 0.0])] * 5
        head = ScriptedHead(probs)
        out = self._run(self._core(head), confidence=torch.zeros(3, 5),
                        early_term_threshold=0.5)
        self.assertEqual(head.calls, [1, 2, 3, 4, 5])
        self.assertTrue((out[2] == -1).all())

    def test_depth_limit_respected(self):
        head = ScriptedHead([torch.full((3,), 0.99)] * 5)
        out = self._run(self._core(head), confidence=torch.zeros(3, 2),
                        early_term_threshold=0.5, depth=2)
        self.assertEqual(head.calls, [1, 2])
        self.assertEqual(out.shape, (3, 2))

    def test_threshold_validation(self):
        with self.assertRaises(ValueError):
            DFly2Core(TinyBackbone(), pick_tokens=ScriptedHead([torch.ones(3)]),
                      mask_token_id=VOCAB - 1, early_term_threshold=0.0)
        with self.assertRaises(ValueError):
            DFly2Core(TinyBackbone(), pick_tokens=ScriptedHead([torch.ones(3)]),
                      mask_token_id=VOCAB - 1, early_term_threshold=1.5)
        core = self._core(ScriptedHead([torch.full((3,), 0.99)] * 5))
        with self.assertRaises(ValueError):
            self._run(core, confidence=torch.zeros(3, 5), early_term_threshold=-0.1)

    def test_trailing_slots_are_never_real_tokens(self):
        head = ScriptedHead([torch.full((3,), 0.05)] * 5,
                            tokens_by_slot=[torch.tensor([11, 12, -1])] * 5)
        out = self._run(self._core(head), confidence=torch.zeros(3, 5),
                        early_term_threshold=0.9)
        # Only slot 1 was computed; every trailing slot is exactly -1.
        self.assertEqual(head.calls, [1])
        self.assertTrue((out[:, 1:] == -1).all())


if __name__ == '__main__':
    unittest.main()
