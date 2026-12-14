"""CPU guards against misaligned contexts and float-equality hiding bit changes."""
import hashlib
import json
import unittest

import torch
from splitk_model_equality import identity, same


class ModelGateAlignment(unittest.TestCase):
    def packet(self, history=None):
        history = [1, 2] if history is None else history
        return dict(layer=8, stage='layer_output', selected_rows=[0, 1],
                    query_boundaries=[0, 2], histories=[dict(accepted_prefix=history)],
                    positions=torch.tensor([2, 3]), input_ids=torch.tensor([5, 6]),
                    input_prefix_sha256=[hashlib.sha256(json.dumps(p).encode()).hexdigest()
                                         for p in (history, history + [5])])

    def test_history_position_and_current_token_are_aligned(self):
        packet = self.packet()
        self.assertEqual(identity(packet, 0)[3:5], (2, 5))
        self.assertEqual(identity(packet, 1)[3:5], (3, 6))
        other = self.packet([1, 3])
        self.assertNotEqual(identity(packet, 0), identity(other, 0))
        packet['histories'][0]['accepted_prefix'] = [9, 9]
        with self.assertRaisesRegex(RuntimeError, 'alignment'):
            identity(packet, 0)

    def test_byte_comparison_checks_shape_dtype_signed_zero_and_nan_payload(self):
        plus, minus = torch.tensor([0.0]), torch.tensor([-0.0])
        self.assertTrue(torch.equal(plus, minus))
        self.assertFalse(same(plus, minus))
        self.assertFalse(same(plus, plus.to(torch.bfloat16)))
        self.assertFalse(same(plus, plus.reshape(1, 1)))
        a = torch.tensor([0x7fc00000], dtype=torch.int32).view(torch.float32)
        b = torch.tensor([0x7fc00001], dtype=torch.int32).view(torch.float32)
        self.assertFalse(same(a, b))
        self.assertTrue(same(a, a.clone()))

    def test_incorrect_tensor_hash_is_rejected(self):
        reference = torch.arange(8, dtype=torch.uint8)
        changed = reference.clone()
        changed[3] = 0xAB
        self.assertFalse(same(reference, changed))
        self.assertTrue(same(reference, reference.clone()))

    def test_duplicate_comparison_keys_collapse_to_one_identity(self):
        history = [1, 2]
        digest = hashlib.sha256(json.dumps(history).encode()).hexdigest()
        packet = dict(layer=8, stage='layer_output', selected_rows=[0, 1],
                      query_boundaries=[0, 1, 2],
                      histories=[dict(accepted_prefix=history), dict(accepted_prefix=history)],
                      positions=torch.tensor([2, 2]), input_ids=torch.tensor([5, 5]),
                      input_prefix_sha256=[digest, digest])
        self.assertEqual(identity(packet, 0), identity(packet, 1))

    def test_missing_and_unexpected_comparisons_are_distinguishable(self):
        reference = self.packet()
        candidate = self.packet(history=[1, 3])
        golden = {identity(reference, 0), identity(reference, 1)}
        observed = {identity(reference, 0), identity(candidate, 1)}
        self.assertEqual(golden - observed, {identity(reference, 1)})
        self.assertEqual(observed - golden, {identity(candidate, 1)})
        self.assertNotEqual(identity(reference, 0), identity(candidate, 0))

    def test_mismatched_accepted_token_history_is_rejected(self):
        packet = self.packet()
        packet['histories'][0]['accepted_prefix'] = [7, 7]
        with self.assertRaisesRegex(RuntimeError, 'alignment'):
            identity(packet, 0)


if __name__ == '__main__':
    unittest.main()
