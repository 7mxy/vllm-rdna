import unittest
from types import SimpleNamespace as NS

import torch

from runner_adapter import EagerRunnerAdapter, swa_request_rows


class RunnerAdapterTest(unittest.TestCase):
    def test_mixed_temperature_and_reordered_request_slots(self):
        cache = torch.full((3, 2, 528), 127, dtype=torch.uint8)
        cache[..., :512] = 0x38
        attn = [NS(compress_ratio=1, compressed_cache_prefix="global",
                   swa_cache_layer=NS(prefix=str(i), kv_cache=cache),
                   _compressed_kv_cache=lambda: cache) for i in range(3)]
        metadata = {key: NS(block_table=torch.tensor([[1], [2]])) for key in ("global", "0", "1", "2")}
        batch = NS(num_reqs=2, num_tokens=2, has_structured_output_reqs=False,
                   idx_mapping=torch.tensor([2, 0]), positions=torch.tensor([0, 0]),
                   query_start_loc=torch.arange(3), seq_lens=torch.ones(2, dtype=torch.long))

        def core(bonus, anchors, active, hidden, layers, *, depth):
            self.assertEqual(bonus.tolist(), [99, 77])
            self.assertEqual(anchors.tolist(), [1, -1])
            self.assertEqual(hidden.tolist(), [[55.0], [0.0]])
            self.assertEqual(len(layers), 3)
            return bonus[:, None].expand(-1, depth).masked_fill(~active[:, None], -1)

        adapter = EagerRunnerAdapter(core, attn, 450560)
        adapter.capture.begin_step()
        picks = torch.full((2, 512), -1, dtype=torch.int32)
        picks[:, 0] = 0
        for layer in adapter.capture.layers:
            adapter.capture.record(layer, torch.arange(2), batch.positions, picks)
        drafts = adapter.propose(batch, metadata, torch.tensor([[55.], [66.]]), torch.ones(2),
                                 torch.zeros(2), torch.tensor([[77], [0], [99]]), torch.tensor([0.7, 0., 0.]), depth=3)
        self.assertEqual(drafts.tolist(), [[99, 99, 99, -1, -1], [-1] * 5])
        self.assertIsNone(adapter.capture.snapshots)
        adapter.proposal_width = 3
        missing = adapter.propose(batch, None, None, None, None, torch.tensor([[77], [0], [99]]), None, depth=3)
        self.assertEqual(missing.tolist(), [[-1] * 3, [-1] * 3])
        with self.assertRaisesRegex(ValueError, 'verifier width'):
            adapter.propose(batch, None, None, None, None, torch.tensor([[77], [0], [99]]), None, depth=4)

    def test_target_capture_masks_padding_and_refuses_trimmed_metadata(self):
        attn = NS(swa_cache_layer=NS(prefix="swa"))
        metadata = {"swa": NS(token_to_req_indices=torch.tensor([1, 0, 0]),
                              is_valid_token=torch.tensor([True, True, False]))}
        self.assertEqual(swa_request_rows(attn, torch.arange(3), metadata).tolist(), [1, 0, -1])
        self.assertIsNone(swa_request_rows(attn, torch.arange(2), metadata))
