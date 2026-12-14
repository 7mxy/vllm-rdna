import hashlib
import json
from pathlib import Path
import struct
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from csr_contract import consumed_extent, validate_prefix


class CSRContractTest(unittest.TestCase):
    def test_overallocated_buffer_ignores_invalid_tail(self):
        raw = struct.pack('<6i', 1, 3, 5, -999, 2147483647, -2147483648)
        self.assertEqual(validate_prefix(raw, [0, 2, 2, 3], 3, 8, True), raw[:12])

    def test_exact_size_and_empty_rows(self):
        raw = struct.pack('<3i', 1, 3, 5)
        self.assertEqual(validate_prefix(raw, [0, 2, 2, 3], 3, 8, True), raw)
        self.assertEqual(validate_prefix(b'', [0], 0, 0, True), b'')
        self.assertEqual(validate_prefix(struct.pack('<i', -999), [0, 0, 0], 2, 8, True), b'')

    def test_invalid_pointer_shapes_offsets_and_bounds(self):
        for capacity, ptr, rows in [(3, [0, 4], 1), (3, [1, 2], 1), (3, [0, 2, 1], 2),
                                    (3, [0, -1], 1), (3, [0, 1], 2), (3, [0, 1.0], 1)]:
            with self.subTest(ptr=ptr), self.assertRaises(ValueError):
                consumed_extent(capacity, ptr, rows)

    def test_invalid_active_indices_and_bad_sort_are_rejected(self):
        for values in ([-1, 2], [1, 8], [3, 1]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                validate_prefix(struct.pack('<2i', *values), [0, 2], 1, 8, True)
        with self.assertRaises(ValueError):
            validate_prefix(b'bad', [0], 0, 8)

    def test_saved_native_selected_rows_replay(self):
        roots = [Path(__file__).parent.parent / 'firstdiv-20261103' / ('capture-%d/indexer_inputs' % i)
                 for i in range(2)]
        count = 0
        for root in roots:
            for path in root.glob('*.json'):
                h = json.loads(path.read_text())
                item = h['components']['selection']
                raw = (root / item['file']).read_bytes()
                self.assertEqual(hashlib.sha256(raw).hexdigest(), item['sha256'])
                n = len(raw) // 4
                bound = h['components']['k']['shape'][0]
                actual = validate_prefix(raw + struct.pack('<2i', -999, 2147483647), [0, n], 1, bound)
                self.assertEqual(actual, raw)
                count += 1
        self.assertGreater(count, 0)
        print('CPU_REPLAY saved native selected-ID payloads:', count,
              '(not a replay of unavailable consumed-attention CSR captures)')


class AdapterReplayTest(unittest.TestCase):
    def test_actual_capture_adapter_cpu_overallocation_and_empty_row(self):
        import torch
        import boundary43 as b
        import boundary43_kv_capture as capture
        self.assertFalse(torch.cuda.is_initialized())
        kv = torch.arange(16, dtype=torch.float32).reshape(8, 2)
        indices = torch.tensor([1, 3, 5, -999, 2147483647], dtype=torch.int32)
        original = indices.clone()
        indptr = torch.tensor([0, 2, 2, 3], dtype=torch.int32)
        sink = torch.tensor([1.0, 2.0])
        state = dict(rank=0, step=0, rows=[],
            full_receipt=dict(positions=[0, 1, 2], request_ids=['cpu']),
            manifest=dict(execution='cpu', operations=dict(layer=2, stages=[])))
        attn = SimpleNamespace(_debug_layer_idx=2, compress_ratio=4, scale=0.125)
        token = b.CURRENT.set(state)
        try:
            with patch.dict(sys.modules, {'vllm.models.deepseek_v4.amd.rdna.attention':
                    SimpleNamespace(_CANONICAL_PREFILL_INDICES=True)}), \
                 patch('row_fingerprints.emit') as emit:
                capture.capture_referenced_kv(attn, 0, 3, kv, indices, indptr, sink)
                _, h, arrays = emit.call_args.args
                self.assertEqual(h['allocated_capacity'], 5)
                self.assertEqual(h['consumed_nnz'], 3)
                self.assertEqual(h['consumed_lengths'], [2, 0, 1])
                self.assertEqual(len(arrays['consumed_order']), 3 * 32)
                self.assertEqual(h['kv_union_sha256'], b.digest(b.raw(kv[[1, 3, 5]])))
        finally:
            b.CURRENT.reset(token)
        self.assertTrue(torch.equal(indices, original))
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
