"""CPU tests of exact expert payload arithmetic and coupled profile anchors."""
import unittest

from prepare_context_candidate import render, slot_bytes


class ContextPreparationTests(unittest.TestCase):
    def test_slot_payload_sums_all_three_matrices_per_layer(self):
        weights = {f'{layer}.{matrix}': dict(n_bytes=384*amount, n_experts=384)
                   for layer in (0, 1) for matrix, amount in [('w1', 10), ('w2', 20), ('w3', 30)]}
        self.assertEqual(slot_bytes(weights)[0], 120)

    def test_incomplete_or_nonintegral_payload_fails(self):
        with self.assertRaises(ValueError):
            slot_bytes({'0.w1': dict(n_bytes=10, n_experts=3)})
        with self.assertRaises(ValueError):
            slot_bytes({'0.w1': dict(n_bytes=12, n_experts=3)})

    def test_profile_preserves_static_slots_and_does_not_enable_prefix(self):
        source = '#!/bin/bash\nexport MAXLEN=450560 IQ_LRU=21 IQ_HOT=50 GPU_UTIL=0.96\nexec bash launcher.sh\n'
        candidate = render(source)
        self.assertIn('MAXLEN=131072 IQ_LRU=22 IQ_HOT=51 GPU_UTIL=0.96', candidate)
        self.assertNotIn('--enable-prefix-caching', candidate)
        self.assertIn('DSV41_CANDIDATE_WINDOW', candidate)


if __name__ == '__main__':
    unittest.main()
