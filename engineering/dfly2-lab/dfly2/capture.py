"""Step-scoped snapshots of target picks before the shared buffer is reused."""

import json
import os
from functools import wraps
from typing import NamedTuple

import torch

_S = {}


class Snapshot(NamedTuple):
    batch_rows: torch.Tensor
    positions: torch.Tensor
    picks: torch.Tensor


class TargetPickCapture:
    """Record logical identities, not packed offsets (bounded replay trims rows)."""

    layers = (28, 32, 36)

    def __init__(self, topk=512):
        self.topk = topk
        self.snapshots = None
        self.generation = 0
        self.publications = {}

    def begin_step(self):
        if self.snapshots is not None:
            raise RuntimeError("previous DFly2 capture step not closed")
        self.snapshots = {layer: [] for layer in self.layers}
        self.generation += 1
        self.publications.clear()

    def end_step(self):
        self.snapshots = None
        self.publications.clear()

    def publish(self, owner, rows, positions, buffer):
        """Called only after an actual indexer write in the active target forward.

        Store identities as well as the buffer object: packed row numbers are
        meaningful only inside this forward, never across scheduler steps.
        A publication replaces any earlier writer for the same shared buffer.
        """
        if self.snapshots is None:
            return
        if (rows.shape != positions.shape or positions.ndim != 1
                or buffer.ndim != 2 or buffer.shape[0] < positions.numel()
                or buffer.shape[1] != self.topk):
            self.publications.pop(id(buffer), None)
            return
        owner_rows, owner_positions = rows.clone(), positions.clone()
        ready = None
        if buffer.is_cuda:
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(buffer.device))
        self.publications[id(buffer)] = (
            self.generation, owner, owner_rows, owner_positions, ready)
        if os.environ.get('DFLY2_SERVE_DEBUG') == '1':
            print('DFLY2_OWNER ' + json.dumps(dict(generation=self.generation,
                  owner=owner, rows=positions.numel(), ordered_event=ready is not None)), flush=True)

    def record_shared(self, layer, owner, rows, positions, buffer):
        """Fail closed unless a matching owner wrote this buffer this forward.

        Device-side identity checks suppress mismatched rows without a host
        synchronization. Picks remain in their original logical index order.
        """
        publication = self.publications.get(id(buffer))
        if self.snapshots is None or publication is None:
            if self.snapshots is not None and os.environ.get('DFLY2_SERVE_DEBUG') == '1':
                print('DFLY2_PROVENANCE ' + json.dumps(dict(generation=self.generation,
                      layer=layer, owner=owner, eligible=False, reason='no_publication')), flush=True)
            return False
        generation, actual_owner, owner_rows, owner_positions, ready = publication
        if (generation != self.generation or actual_owner != owner
                or owner_rows.shape != rows.shape or positions.shape != rows.shape):
            return False
        if ready is not None:
            torch.cuda.current_stream(buffer.device).wait_event(ready)
        valid = (owner_rows == rows) & (owner_positions == positions) & (rows >= 0)
        self.record(layer, rows.masked_fill(~valid, -1), positions, buffer)
        if os.environ.get('DFLY2_SERVE_DEBUG') == '1':
            print('DFLY2_PROVENANCE ' + json.dumps(dict(generation=self.generation,
                  layer=layer, owner=owner, eligible=True, rows=positions.numel(),
                  snapshots=len(self.snapshots[layer]))), flush=True)
        return True

    def record(self, layer, batch_rows, positions, picks):
        if self.snapshots is None or layer not in self.snapshots:
            return
        if (positions.ndim != 1 or batch_rows.shape != positions.shape
                or picks.ndim != 2 or picks.shape[0] < positions.numel()
                or picks.shape[1] != self.topk):
            raise ValueError("DFly2 indexer row metadata does not match the shared buffer")
        self.snapshots[layer].append(Snapshot(batch_rows.clone(), positions.clone(),
                                               picks[:positions.numel()].clone()))

    def select(self, layer, batch_rows, positions, active):
        """Return picks and coverage; ambiguous/missing identities fail closed."""
        if self.snapshots is None or layer not in self.snapshots:
            raise RuntimeError("no active DFly2 capture for this layer")
        if positions.ndim != 1 or batch_rows.shape != positions.shape or active.shape != positions.shape:
            raise ValueError("invalid DFly2 query identities")
        chunks = self.snapshots[layer]
        if os.environ.get('DFLY2_SERVE_DEBUG') == '1' and ('sel', layer) not in _S:
            _S[('sel', layer)] = 1
            print('DFLY2_SEL ' + json.dumps(dict(
                layer=int(layer), want_pos=positions.tolist(), want_rows=batch_rows.tolist(),
                chunks=[dict(rows=r.tolist(), pos=p.tolist()) for r, p, _ in chunks])), flush=True)
        out = positions.new_full((positions.numel(), self.topk), -1, dtype=torch.int32)
        count = torch.zeros_like(positions, dtype=torch.int32)
        for rows, pos, picks in chunks:
            if not pos.numel():
                continue
            match = ((batch_rows[:, None] == rows[None, :])
                     & (positions[:, None] == pos[None, :]) & active[:, None]
                     & (rows[None, :] >= 0) & (pos[None, :] >= 0))
            n = match.sum(dim=1, dtype=torch.int32)
            take = picks.index_select(0, match.to(torch.int32).argmax(dim=1))
            out = torch.where((n == 1)[:, None], take, out)
            count = count + n
        found = count == 1
        return out.masked_fill(~found[:, None], -1), found


def wrap_indexer_forward(method, capture, layer, attn, row_metadata, metadata):
    """Observe the short-context fill, including its exact branch conditions."""
    @wraps(method)
    def forward(qr, latent, weights, positions, rotary_emb, *args, **kwargs):
        buffer = attn.topk_indices_buffer
        capture.publications.pop(id(buffer), None)
        md = metadata()
        indexer = attn.indexer
        info = md.get(indexer.k_cache.prefix) if isinstance(md, dict) else None
        short = (info is not None
                 and info.max_seq_len // indexer.compress_ratio <= indexer.topk_tokens
                 and (not buffer.is_cuda or not torch.cuda.is_current_stream_capturing()))
        count = (info.num_decode_tokens + info.num_prefill_tokens) if short else 0
        result = method(qr, latent, weights, positions, rotary_emb, *args, **kwargs)
        if (short and 0 < count == positions.numel()
                and isinstance(result, tuple) and len(result) == 3
                and all(x is None for x in result)):
            rows = row_metadata(attn, positions)
            if rows is not None:
                capture.publish(layer, rows, positions, buffer)
        return result
    return forward


def wrap_sparse_attention(method, capture, layer, row_metadata, eager_break):
    """Build one lab-only graph-break hook for DeepSeekV4Attention.

    `method` is the bound decorated `_sparse_indexer_and_attn`. The caller
    supplies `row_metadata(attn, positions)`, returning packed request rows
    (including -1 for padding) or None for profile/dummy forwards.
    """
    attn = method.__self__
    original = method.__wrapped__
    shared = attn.topk_indices_buffer
    address = shared.data_ptr() if shared is not None else None

    @eager_break
    @wraps(original)
    def forward(hidden_states, index_q, index_q_scale, index_weights, q, kv, positions, out):
        # This OUTER break runs on every replay, including when `original`
        # itself replays kp_v41_attn_replay. Never publish at recording time.
        if capture.snapshots is not None and (attn.topk_indices_buffer is not shared
                or shared is None or shared.data_ptr() != address):
            raise RuntimeError('DFly2 shared index storage changed')
        if index_q is not None:
            capture.publications.pop(id(attn.topk_indices_buffer), None)
        original(attn, hidden_states, index_q, index_q_scale, index_weights, q, kv, positions, out)
        recorded = False
        iq_none = index_q is None
        rows_none = False
        if capture.snapshots is not None:
            rows = row_metadata(attn, positions)
            if rows is not None:
                if attn.indexer is not None and not iq_none:
                    capture.publish(layer, rows, positions, attn.topk_indices_buffer)
                owner = getattr(attn, 'index_source_layer_id', layer)
                if layer in capture.layers:
                    recorded = capture.record_shared(layer, owner, rows, positions,
                                                     attn.topk_indices_buffer)
            else:
                rows_none = True
        if os.environ.get('DFLY2_SERVE_DEBUG') == '1':
            st = _S.setdefault('wrap_stat', {})
            k = ('w', layer)
            s = st.setdefault(k, dict(calls=0, snap=0, nosnap=0, rec=0, rows_none=0,
                                      iq_none=0, decode_calls=0, decode_rec=0,
                                      decode_norec=0, decode_iq_none=0))
            s['calls'] += 1
            s['snap' if capture.snapshots is not None else 'nosnap'] += 1
            if recorded:
                s['rec'] += 1
            elif iq_none:
                s['iq_none'] += 1
            elif rows_none:
                s['rows_none'] += 1
            if positions.numel() <= 16:
                s['decode_calls'] += 1
                if recorded:
                    s['decode_rec'] += 1
                elif iq_none:
                    s['decode_iq_none'] += 1
                else:
                    s['decode_norec'] += 1
            if s['calls'] % 200 == 0:
                print('DFLY2_WRAP ' + json.dumps(dict(layer=int(layer), generation=capture.generation, **s)), flush=True)

    return forward
