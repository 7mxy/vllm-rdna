"""CPU-only tests for the lab RDNA2 sparse-MLA chunk overlay."""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent / 'launch'))
import rdna2_attn_chunk


class FakeModule:
    def __init__(self):
        self.calls = []

        def original(q, kv_cache, swa_k_cache, swa_only, ti, tp, si, sp,
                     attn_sink, scale, output):
            if output is not None:
                output.copy_(q[:, :1, :1].expand_as(output))
            self.calls.append(dict(q=q.clone(), ti=None if ti is None else ti.clone(),
                                   tp=None if tp is None else tp.clone(),
                                   si=None if si is None else si.clone(),
                                   sp=None if sp is None else sp.clone(),
                                   out=None if output is None else output.clone()))
        self._hip_sparse_attn_decode = original


def run(rows, chunk):
    module = FakeModule()
    rdna2_attn_chunk.CHUNK = chunk
    rdna2_attn_chunk.install(module)
    q = torch.arange(rows * 2 * 3, dtype=torch.float32).reshape(rows, 2, 3)
    out = torch.zeros_like(q)
    si = torch.arange(rows * 2, dtype=torch.int32)
    sp = torch.arange(0, 2 * rows + 1, 2, dtype=torch.int32)
    ti = torch.arange(rows * 3, dtype=torch.int32) + 100
    tp = torch.arange(0, 3 * rows + 1, 3, dtype=torch.int32) + 7
    module._hip_sparse_attn_decode(q, 'kv', 'swa', False, ti, tp, si, sp, None, 1.0, out)
    return q, out, si, sp, ti, tp, module.calls


class ChunkTest(unittest.TestCase):
    def test_passthrough_at_or_below_chunk(self):
        for rows in (1, 3, 4):
            q, out, si, sp, ti, tp, calls = run(rows, 4)
            self.assertEqual(len(calls), 1)
            self.assertTrue(torch.equal(calls[0]['q'], q))
            self.assertTrue(torch.equal(calls[0]['sp'], sp))
            self.assertTrue(torch.equal(calls[0]['tp'], tp))

    def test_chunks_keep_absolute_indptr_and_full_indices(self):
        q, out, si, sp, ti, tp, calls = run(6, 4)
        self.assertEqual([c['q'].shape[0] for c in calls], [4, 4])
        self.assertTrue(torch.equal(calls[0]['sp'], sp[0:5]))
        # Tail chunk is padded with empty ranges at the absolute end offset.
        expected = torch.cat((sp[4:7], sp[6:7].expand(2)))
        self.assertTrue(torch.equal(calls[1]['sp'], expected))
        self.assertTrue(torch.equal(calls[0]['si'], si))
        self.assertTrue(torch.equal(calls[1]['si'], si))
        expected_t = torch.cat((tp[4:7], tp[6:7].expand(2)))
        self.assertTrue(torch.equal(calls[1]['tp'], expected_t))
        # Real rows land in the caller's output; padded rows are discarded.
        self.assertTrue(torch.equal(out[0:4], calls[0]['out']))
        self.assertTrue(torch.equal(out[4:6], calls[1]['out'][:2]))

    def test_indptr_offsets_stay_absolute(self):
        _, _, _, sp, _, tp, calls = run(6, 4)
        self.assertEqual(int(calls[0]['sp'][0]), int(sp[0]))
        self.assertEqual(int(calls[1]['sp'][0]), int(sp[4]))
        self.assertEqual(int(calls[1]['tp'][0]), int(tp[4]))
        self.assertEqual(int(calls[1]['sp'][2]), int(sp[6]))

    def test_rejects_mismatched_indptr(self):
        module = FakeModule()
        rdna2_attn_chunk.CHUNK = 4
        rdna2_attn_chunk.install(module)
        q = torch.zeros(6, 2, 3)
        with self.assertRaises(RuntimeError):
            module._hip_sparse_attn_decode(q, 'kv', 'swa', False, None, None,
                                           None, torch.zeros(2, dtype=torch.int32),
                                           None, 1.0, torch.zeros_like(q))


if __name__ == '__main__':
    unittest.main()
