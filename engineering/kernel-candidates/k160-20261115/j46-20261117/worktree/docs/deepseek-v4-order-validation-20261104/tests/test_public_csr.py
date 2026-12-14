"""Self-contained CPU-only CSR contract regressions; never imports GPU tooling."""
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'source'))
from csr_contract import consumed_extent, validate_prefix


class PublicCSRTest(unittest.TestCase):
    def test_overallocated_tail_is_ignored(self):
        raw = struct.pack('<6i', 1, 3, 5, -999, 2147483647, -2147483648)
        self.assertEqual(validate_prefix(raw, [0, 2, 2, 3], 3, 8, True), raw[:12])

    def test_exact_size(self):
        raw = struct.pack('<3i', 1, 3, 5)
        self.assertEqual(validate_prefix(raw, [0, 2, 3], 2, 8, True), raw)

    def test_empty_rows(self):
        self.assertEqual(validate_prefix(b'', [0], 0, 0, True), b'')
        self.assertEqual(validate_prefix(struct.pack('<i', -99), [0, 0, 0], 2, 8, True), b'')

    def test_invalid_pointer_bounds_and_offsets(self):
        for ptr, rows in [([0, 4], 1), ([1, 2], 1), ([0, 2, 1], 2), ([0, -1], 1), ([0, 1], 2)]:
            with self.subTest(ptr=ptr), self.assertRaises(ValueError):
                consumed_extent(3, ptr, rows)

    def test_invalid_consumed_indices_and_order(self):
        for values in ([-1, 2], [1, 8], [3, 1]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                validate_prefix(struct.pack('<2i', *values), [0, 2], 1, 8, True)

    def test_tiny_replay_tail_does_not_change_membership(self):
        for row in ([0], [0, 2], [1, 3, 5], [2, 2, 4]):
            active = struct.pack('<%di' % len(row), *row)
            self.assertEqual(validate_prefix(active + struct.pack('<i', -999),
                [0, len(row)], 1, 8, True), active)


if __name__ == '__main__':
    unittest.main()
