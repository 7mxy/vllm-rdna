"""Cross-layer context assembly keeps requests and cache groups isolated."""

import unittest

import torch

from capture import TargetPickCapture
from context import CacheGroup, assemble_step


class ContextTest(unittest.TestCase):
    def test_partial_capture_and_evicted_swa_disable_only_affected_requests(self):
        capture = TargetPickCapture(topk=2)
        capture.begin_step()
        pos = torch.tensor([0, 0, 0])
        for l in capture.layers:
            capture.record(l, torch.tensor([2, 0, 1]), pos, torch.tensor([[0, -1]] * 3, dtype=torch.int32))
        compressed = torch.full((4, 2, 528), 127, dtype=torch.uint8)
        compressed[:, :, :512] = 0x38
        window = compressed.clone()
        window[:, :, :512] = 0x40
        table = torch.tensor([[1], [2], [3]])
        counts = torch.ones(3, dtype=torch.long)
        global_group = CacheGroup(compressed, table, counts)
        normal = CacheGroup(window, table, counts)
        evicted = CacheGroup(window, torch.tensor([[1], [0], [3]]), counts)
        anchors, active, hidden, layers = assemble_step(
            capture, torch.arange(4), pos, torch.tensor([1, 1, 0]), torch.zeros(3, dtype=torch.long),
            torch.ones(3, 4), global_group, [normal, evicted, normal], 450560, window_size=2,
        )
        self.assertEqual(active.tolist(), [True, False, False])
        self.assertEqual(anchors.tolist(), [1, -1, -1])
        self.assertFalse(hidden[1:].any())
        self.assertTrue((layers[0].latent[0, 0] == 1).all())
        self.assertTrue((layers[0].latent[0, 3] == 2).all())
        self.assertEqual(layers[0].correction_keys[0, 0].tolist(), [0, -1, -1, 3] + [-1] * 6)
        self.assertTrue((layers[0].keys[1:] == -1).all())
