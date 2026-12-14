"""CPU regressions for DFly2 per-layer shared-buffer snapshots."""

import unittest
from functools import wraps
from types import SimpleNamespace
from unittest.mock import patch

import torch

from capture import TargetPickCapture, wrap_sparse_attention, wrap_indexer_forward


class CaptureTest(unittest.TestCase):
    def test_producer_event_precedes_consumer_read(self):
        calls = []
        class Buffer:
            is_cuda = True
            device = 'cuda:0'
            ndim = 2
            shape = (1, 2)
            def __getitem__(self, item):
                calls.append('read')
                return torch.tensor([[1, 0]], dtype=torch.int32)[item]
        event = SimpleNamespace(record=lambda stream: calls.append('record'))
        stream = SimpleNamespace(wait_event=lambda ev: calls.append('wait'))
        c = TargetPickCapture(topk=2)
        rows, pos, buffer = torch.tensor([0]), torch.tensor([1]), Buffer()
        with patch('torch.cuda.Event', return_value=event), patch('torch.cuda.current_stream', return_value=stream):
            c.begin_step()
            calls.append('write_enqueued')
            c.publish(24, rows, pos, buffer)
            c.record_shared(28, 24, rows, pos, buffer)
        self.assertEqual(calls, ['write_enqueued', 'record', 'wait', 'read'])

    def test_integrated_short_owner_and_none_query_consumer(self):
        def eager(fn):
            @wraps(fn)
            def call(*a, **kw):
                return fn(*a, **kw)
            return call

        class Attention:
            index_source_layer_id = 24
            def __init__(self, buffer):
                self.topk_indices_buffer = buffer
                self.indexer = None

            @eager
            def run(self, hs, iq, scale, weights, q, kv, positions, out):
                if iq is not None:
                    self.topk_indices_buffer[:positions.numel()].copy_(iq)

        c = TargetPickCapture(topk=2)
        buffer = torch.full((2, 2), -1, dtype=torch.int32)
        owner, consumer = Attention(buffer), Attention(buffer)
        md = SimpleNamespace(max_seq_len=2, num_decode_tokens=2, num_prefill_tokens=0)
        rows, pos = torch.tensor([0, 1]), torch.tensor([1, 0])
        def short(qr, latent, weights, positions, rotary, *args, **kwargs):
            buffer.copy_(torch.tensor([[1, 0], [0, -1]]))
            return None, None, None
        owner.indexer = SimpleNamespace(k_cache=SimpleNamespace(prefix='k'),
                                        compress_ratio=1, topk_tokens=2)
        fill = wrap_indexer_forward(short, c, 24, owner, lambda *_: rows, lambda: {'k': md})
        hook = wrap_sparse_attention(consumer.run, c, 28, lambda *_: rows, eager)
        c.begin_step()
        hook(None, None, None, None, None, None, pos, None)
        self.assertFalse(c.snapshots[28])
        fill(None, None, None, pos, None)
        hook(None, None, None, None, None, None, pos, None)
        buffer.fill_(42)
        picks, found = c.select(28, rows, pos, rows >= 0)
        self.assertEqual(found.tolist(), [True, True])
        self.assertEqual(picks.tolist(), [[1, 0], [0, -1]])
        c.end_step()
        c.begin_step()
        hook(None, None, None, None, None, None, pos, None)
        self.assertFalse(c.snapshots[28])
        # None-return without satisfying the real fill branch must not publish.
        md.max_seq_len = 100
        fill(None, None, None, pos, None)
        hook(None, None, None, None, None, None, pos, None)
        self.assertFalse(c.snapshots[28])

    def test_generation_and_owner_provenance(self):
        c = TargetPickCapture(topk=2)
        rows, pos = torch.tensor([0, 1]), torch.tensor([9, 3])
        buffer = torch.tensor([[8, 2], [1, 0]], dtype=torch.int32)
        # Warmup cannot publish a valid serving record.
        c.publish(24, rows, pos, buffer)
        c.begin_step()
        self.assertFalse(c.record_shared(28, 24, rows, pos, buffer))
        c.publish(24, rows, pos, buffer)
        self.assertFalse(c.record_shared(28, 20, rows, pos, buffer))
        self.assertTrue(c.record_shared(28, 24, rows, pos, buffer))
        picks, found = c.select(28, rows, pos, rows >= 0)
        self.assertTrue(found.all())
        self.assertEqual(picks.tolist(), buffer.tolist())
        c.end_step()
        c.begin_step()
        self.assertFalse(c.record_shared(28, 24, rows, pos, buffer))

    def test_shared_identity_changes_fail_closed(self):
        rows, pos = torch.tensor([0, 1]), torch.tensor([9, 3])
        buffer = torch.tensor([[8, 2], [1, 0]], dtype=torch.int32)
        # Request reorder, rollback, cancellation/padding, changed lengths.
        for new_rows, new_pos in ((rows.flip(0), pos), (rows, pos - 1),
                                  (torch.tensor([-1, 1]), pos),
                                  (rows[:1], pos[:1])):
            with self.subTest(rows=new_rows, pos=new_pos):
                c = TargetPickCapture(topk=2)
                c.begin_step()
                c.publish(24, rows, pos, buffer)
                c.record_shared(28, 24, new_rows, new_pos, buffer)
                _, found = c.select(28, new_rows, new_pos, new_rows >= 0)
                expected = ((new_rows == rows) & (new_pos == pos) & (new_rows >= 0)
                            if new_rows.shape == rows.shape else torch.zeros_like(new_rows, dtype=torch.bool))
                self.assertEqual(found.tolist(), expected.tolist())

    def test_overwrite_and_partial_owner_reject(self):
        c = TargetPickCapture(topk=2)
        rows, pos = torch.tensor([0, 1]), torch.tensor([9, 3])
        buffer = torch.tensor([[8, 2], [1, 0]], dtype=torch.int32)
        c.begin_step()
        c.publish(24, rows, pos, buffer)
        c.publish(26, rows, pos, buffer)
        self.assertFalse(c.record_shared(28, 24, rows, pos, buffer))
        c.publish(24, rows, pos, buffer[:1])
        self.assertFalse(c.record_shared(28, 24, rows, pos, buffer[:1]))

    def test_shared_buffer_overwrite_and_trimmed_rows(self):
        capture = TargetPickCapture(topk=2)
        shared = torch.tensor([[12, 10], [11, 2], [99, 98]], dtype=torch.int32)
        capture.begin_step()
        capture.record(28, torch.tensor([1, 0]), torch.tensor([12, 12]), shared)
        shared.fill_(42)
        capture.record(32, torch.tensor([0]), torch.tensor([12]), shared)
        reqs, pos = torch.tensor([0, 1, 0]), torch.tensor([12, 12, 13])
        active = torch.ones(3, dtype=torch.bool)
        picks, found = capture.select(28, reqs, pos, active)
        self.assertEqual(picks.tolist(), [[11, 2], [12, 10], [-1, -1]])
        self.assertEqual(found.tolist(), [True, True, False])
        capture.end_step()
        capture.begin_step()
        picks, found = capture.select(28, reqs, pos, active)
        self.assertFalse(found.any())
        self.assertTrue((picks == -1).all())

    def test_duplicates_fail_closed_inside_graph_break(self):
        breaks = []

        def eager_break(fn):
            @wraps(fn)
            def call(*args):
                breaks.append(fn.__name__)
                return fn(*args)
            return call

        class Attention:
            indexer = object()
            topk_indices_buffer = torch.zeros((1, 2), dtype=torch.int32)

            @eager_break
            def run(self, hidden_states, index_q, index_q_scale, index_weights, q, kv, positions, out):
                self.topk_indices_buffer[0] = torch.tensor([4, 2])

        attn = Attention()
        capture = TargetPickCapture(topk=2)
        hook = wrap_sparse_attention(attn.run, capture, 28, lambda _, p: p.new_zeros(p.shape), eager_break)
        capture.begin_step()
        for _ in range(2):
            hook(None, object(), None, None, None, None, torch.tensor([7]), None)
        self.assertEqual(breaks, ["run", "run"])
        rows = torch.tensor([0])
        picks, found = capture.select(28, rows, torch.tensor([7]), rows == 0)
        self.assertFalse(found.item())
        self.assertEqual(picks.tolist(), [[-1, -1]])
