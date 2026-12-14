"""CPU-only regressions for the DFly2 launcher-independent address planner."""

import unittest

import torch

from reuse_cache import gather_fp8_latents
from reuse_inputs import block_table_slots, reuse_positions, select_draft_rows


class ReuseInputsTest(unittest.TestCase):
    def test_rejections_and_window_boundaries(self):
        rows = select_draft_rows(
            torch.tensor([0, 4, 7, 8, 9]),
            torch.tensor([9, 10, 11, 12, 190, 191, 192, 2, 194]),
            torch.tensor([2, 3, 0, 1]), torch.tensor([2, 0, 0, 0]), 200,
        )
        self.assertEqual(rows.source.tolist(), [1, 6, -1, -1])
        self.assertEqual(rows.anchor.tolist(), [11, 193, -1, -1])
        snapshot = torch.full((9, 4), -1, dtype=torch.int32)
        snapshot[1] = torch.tensor([10, 4, 11, -1])
        snapshot[6] = torch.tensor([0, 192, 191, -1])
        topk, swa = reuse_positions(rows, snapshot, window=4, topk=4)
        self.assertEqual(topk.tolist(), [[10, 4, -1, -1], [0, 192, 191, -1], [-1] * 4, [-1] * 4])
        self.assertEqual(swa.tolist(), [[7, 8, 9, 10], [189, 190, 191, 192], [-1] * 4, [-1] * 4])

    def test_reject_all_cannot_borrow_the_previous_requests_row(self):
        rows = select_draft_rows(torch.tensor([0, 1, 2]), torch.tensor([0, 4]),
                                 torch.ones(2), torch.tensor([0, 1]), 7)
        self.assertEqual(rows.anchor.tolist(), [1, -1])
        _, swa = reuse_positions(rows, torch.zeros((2, 1)), window=4, topk=1)
        self.assertEqual(swa.tolist(), [[-1, -1, -1, 0], [-1] * 4])

    def test_450k_boundary_and_empty_query(self):
        rows = select_draft_rows(torch.tensor([0, 1, 2]), torch.tensor([450553, 450554]),
                                 torch.ones(2), torch.zeros(2), 450560)
        self.assertEqual(rows.anchor.tolist(), [450554, -1])
        rows = select_draft_rows(torch.tensor([0, 0]), torch.empty(0),
                                 torch.zeros(1), torch.zeros(1), 450560)
        self.assertFalse(rows.active.item())

    def test_physical_slots_exclude_invalid_null_and_stale_pages(self):
        slots = block_table_slots(
            torch.tensor([[-1, 0, 3, 4, 7, 8, 12, 16], [0, 3, 4, 7, 8, 11, 12, 16]]),
            torch.tensor([[5, 0, 7, 2], [3, 8, -1, 4]]), 4, 8,
            valid_page_counts=torch.tensor([2, 4]),
        )
        self.assertEqual(slots.tolist(), [[-1, 20, 23, -1, -1, -1, -1, -1], [12, 15, -1, -1, -1, -1, 16, -1]])

    def test_mxfp8_inline_scales_and_padded_page_stride(self):
        backing = torch.zeros((3, 2 * 528 + 32), dtype=torch.uint8)
        cache = backing[:, :2 * 528].view(3, 2, 528)
        cache[1, 1, :512] = 0x38  # OCP E4M3 one
        cache[1, 1, 512:] = 127
        cache[1, 1, 513] = 128
        cache[2, 0, :512] = 0x40  # two
        cache[2, 0, 512:] = 127
        cache[0].fill_(255)  # null page contents are not usable
        values, valid = gather_fp8_latents(cache, torch.tensor([[3, 4, 0, -1, 6]]))
        expected = torch.ones((512,), dtype=torch.bfloat16)
        expected[32:64] = 2
        torch.testing.assert_close(values[0, 0], expected, atol=0, rtol=0)
        self.assertTrue((values[0, 1] == 2).all())
        self.assertFalse(values[0, 2:].any())
        self.assertEqual(valid.tolist(), [[True, True, False, False, False]])

    def test_legacy_page_tail_scales_and_native_rope_bytes(self):
        backing = torch.zeros((2, 2 * 584 + 64), dtype=torch.uint8)
        cache = backing[:, :2 * 584].view(2, 2, 584)
        backing[1, 576:576 + 448] = 0x38
        backing[1, 576 + 448:2 * 576] = torch.full((64,), -3, dtype=torch.bfloat16).view(torch.uint8)
        # The second token's first scale is after *both* tokens' payloads.
        backing[1, 2 * 576 + 8:2 * 576 + 15] = 128
        values, valid = gather_fp8_latents(cache, torch.tensor([[3]], dtype=torch.int32))
        self.assertTrue(valid.item())
        self.assertTrue((values[..., :448] == 2).all())
        self.assertTrue((values[..., 448:] == -3).all())


if __name__ == "__main__":
    unittest.main()
