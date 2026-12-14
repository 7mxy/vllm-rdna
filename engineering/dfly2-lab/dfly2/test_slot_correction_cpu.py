"""Compare the deployment head against the training model's gated correction."""

import unittest

import torch
from torch import nn

from angelspec.models.draft.dflash import HiddenStatesCorrection
from draft_core import DFly2Core, compact_layer
from test_draft_core_cpu import TinyBackbone


class SlotCorrectionTest(unittest.TestCase):
    def test_greedy_branch_depths_padding_and_request_isolation(self):
        torch.manual_seed(41)
        model = TinyBackbone()
        # TinyBackbone defines a method of the same name. Use a plain module
        # exposing the serving interfaces with a real hidden-correction module.
        backbone = nn.Module()
        backbone.layers = model.layers
        backbone.embed_tokens = model.embed_tokens
        backbone.forward = model.forward
        backbone.mtp_fusion = model.mtp_fusion
        backbone.hidden_correction = HiddenStatesCorrection(8, 8, 16, attention=model.attn)
        nn.init.normal_(backbone.hidden_correction.down_proj.weight)
        vocab = nn.Linear(8, 17, bias=False)
        reference = DFly2Core(backbone, vocab, mask_token_id=16)
        optimized = DFly2Core(backbone, vocab, mask_token_id=16, slot_correction=True)
        bonus = torch.tensor([3, 7, -1])
        anchor = torch.tensor([19, 12, -1])
        active = anchor >= 0
        previous = torch.randn(3, 8)
        rows, swa = torch.randn(3, 11, 4), torch.randn(3, 6, 4)
        valid = torch.rand(3, 11) < 0.7
        valid[1] = False
        wvalid = torch.rand(3, 6) < 0.7
        wvalid[1] = False
        layers = [compact_layer(rows, valid, swa, wvalid, active, alignment=4)]
        with torch.inference_mode():
            for depth in range(1, 6):
                ref = reference(bonus, anchor, active, previous, layers, depth=depth)
                tested = optimized(bonus, anchor, active, previous, layers, depth=depth)
                torch.testing.assert_close(tested, ref, rtol=0, atol=0)
                self.assertEqual(tested[-1].tolist(), [-1] * depth)


if __name__ == '__main__':
    unittest.main()
