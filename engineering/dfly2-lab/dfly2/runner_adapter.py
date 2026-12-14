"""Eager V2 runner bridge. The lab caller owns installation and step lifecycle."""

import os

import torch

from capture import TargetPickCapture, wrap_sparse_attention, wrap_indexer_forward
from context import CacheGroup, assemble_step
from live_replay import replay_from_environment

_S = {}


def swa_request_rows(attn, positions, metadata):
    """Map each query row to its packed request index.

    The SWA metadata publishes ``token_to_req_indices``/``is_valid_token``.
    When a decode step omits or slices those, derive the identical mapping from
    the device ``query_start_loc``: query rows are contiguous per request, so
    ``searchsorted`` is exact, not a guessed offset. No host sync.
    """
    swa = metadata.get(attn.swa_cache_layer.prefix) if isinstance(metadata, dict) else None
    reason = None
    if swa is None:
        reason = 'no_meta'
    elif swa.token_to_req_indices is None:
        reason = 'no_t2r'
    elif swa.is_valid_token is None:
        reason = 'no_valid'
    elif swa.token_to_req_indices.shape != positions.shape:
        reason = 't2r_shape'
    elif swa.is_valid_token.shape != positions.shape:
        reason = 'valid_shape'
    if os.environ.get('DFLY2_SERVE_DEBUG') == '1' and reason:
        key = ('swa', attn.swa_cache_layer.prefix, reason)
        if key not in _S:
            _S[key] = 1
            import json as _json
            print('DFLY2_SWAROWS ' + _json.dumps(dict(
                prefix=str(attn.swa_cache_layer.prefix), reason=reason,
                pos=int(positions.numel()), meta_dict=isinstance(metadata, dict),
                t2r=None if swa is None or swa.token_to_req_indices is None else int(swa.token_to_req_indices.numel()),
                valid=None if swa is None or swa.is_valid_token is None else int(swa.is_valid_token.numel()))), flush=True)
    if swa is not None and swa.token_to_req_indices is not None and swa.is_valid_token is not None:
        rows, valid = swa.token_to_req_indices, swa.is_valid_token
        if rows.shape == positions.shape and valid.shape == positions.shape:
            return rows.masked_fill(~valid, -1)
    qs = None if swa is None else getattr(swa, 'query_start_loc', None)
    if qs is None or qs.numel() < 2:
        return None
    idx = torch.arange(positions.numel(), device=positions.device)
    rows = torch.searchsorted(qs[1:].to(torch.int64), idx, right=True)
    return rows.to(positions.dtype)


class EagerRunnerAdapter:
    """Captures three target layers, reads their KV, and emits stock draft IDs."""

    def __init__(self, core, attention, max_model_len, *, fnuz=False):
        self.core = core
        self.attention = tuple(attention)
        self.max_model_len = max_model_len
        self.fnuz = fnuz
        self.capture = TargetPickCapture()
        self.replay = replay_from_environment()
        if len(self.attention) != 3 or any(a.compress_ratio != 1 for a in self.attention):
            raise ValueError("DFly2 requires three ratio-1 target attention layers")
        if len({a.compressed_cache_prefix for a in self.attention}) != 1 or not self.attention[0].compressed_cache_prefix:
            raise ValueError("DFly2 requires a common compressed-cache source")

    def install_capture(self, get_metadata, eager_break, sources=None):
        # Bind at startup, before the first target compile or graph capture.
        owners = dict(sources or zip(self.capture.layers, self.attention, strict=True))
        owners.update(zip(self.capture.layers, self.attention, strict=True))
        rows = lambda attn, p: swa_request_rows(attn, p, get_metadata())
        for layer, attn in owners.items():
            if attn.indexer is not None:
                attn.indexer.forward = wrap_indexer_forward(
                    attn.indexer.forward, self.capture, layer, attn, rows, get_metadata)
            attn._sparse_indexer_and_attn = wrap_sparse_attention(
                attn._sparse_indexer_and_attn, self.capture, layer, rows, eager_break)

    @staticmethod
    def _cache_group(cache, metadata, seq_lens, batch, fnuz):
        if metadata.block_table.shape[0] < batch or seq_lens.shape[0] < batch:
            raise ValueError("incomplete DFly2 cache metadata")
        seq = seq_lens[:batch].long()
        block = cache.shape[1]
        return CacheGroup(cache, metadata.block_table[:batch], (seq + block - 1) // block, fnuz)

    @torch.no_grad()
    def propose(self, batch, metadata, normalized_target_hidden, sampled, rejected,
                last_sampled, temperature, *, depth=5, confidence=None):
        if not 0 <= depth <= 5:
            raise ValueError("invalid DFly2 depth")
        width = getattr(self, 'proposal_width', 5)
        if depth > width:
            raise ValueError('DFly2 depth exceeds the verifier width')
        empty = last_sampled.new_full((batch.num_reqs, width), -1, dtype=torch.long)
        if self.capture.snapshots is None:
            return empty  # profile/dummy must be accounted for by the caller
        try:
            if depth == 0 or batch.has_structured_output_reqs or not isinstance(metadata, dict):
                if os.environ.get('DFLY2_SERVE_DEBUG') == '1':
                    import json as _json
                    reason = ('depth_zero' if depth == 0 else 'structured_output'
                              if batch.has_structured_output_reqs else 'missing_metadata')
                    print('DFLY2_SKIP ' + _json.dumps(dict(
                        generation=self.capture.generation, reason=reason,
                        request_ids=list(getattr(batch, 'req_ids', [])))), flush=True)
                return empty
            compressed = self._cache_group(self.attention[0]._compressed_kv_cache(),
                                           metadata[self.attention[0].compressed_cache_prefix],
                                            batch.seq_lens, batch.num_reqs, self.fnuz)
            windows = [self._cache_group(a.swa_cache_layer.kv_cache, metadata[a.swa_cache_layer.prefix],
                                         batch.seq_lens, batch.num_reqs, self.fnuz) for a in self.attention]
            idx = batch.idx_mapping[:batch.num_reqs].long()
            eligible_sampled = sampled.masked_fill(temperature.index_select(0, idx) != 0, 0)
            # req_states.last_sampled_tokens is [max_num_reqs, 1]; the core and
            # the verifier contract are per-request 1-D token ids.
            bonus = last_sampled.index_select(0, idx).reshape(-1)
            anchors, active, hidden, layers = assemble_step(
                self.capture, batch.query_start_loc[:batch.num_reqs + 1], batch.positions[:batch.num_tokens],
                eligible_sampled, rejected, normalized_target_hidden[:batch.num_tokens], compressed, windows,
                self.max_model_len,
            )
            # All TP ranks execute the same draft collectives even if some
            # rows are inactive. The stock verifier handles -1 placeholders.
            recording = None
            if self.replay is not None:
                recording = self.replay.begin(self.core, dict(
                    generation=self.capture.generation,
                    request_ids=list(batch.req_ids), bonus=bonus, anchors=anchors,
                    active=active, normalized_hidden=hidden, layers=layers, depth=depth,
                    correction_source=self.core.correction_source,
                    mask_token_id=self.core.mask_token_id,
                    query_start=batch.query_start_loc[:batch.num_reqs + 1],
                    positions=batch.positions[:batch.num_tokens],
                    input_ids=batch.input_ids[:batch.num_tokens],
                    idx_mapping=idx, seq_lens=batch.seq_lens[:batch.num_reqs],
                    sampled=sampled, rejected=rejected,
                    snapshots={str(k): list(v) for k, v in self.capture.snapshots.items()}),
                    sampled, rejected)
            proposals = None
            try:
                kwargs = {} if confidence is None else {'confidence': confidence}
                proposals = self.core(bonus, anchors, active, hidden, layers, depth=depth, **kwargs)
                empty[:, :depth] = proposals
            finally:
                if self.replay is not None:
                    self.replay.finish(recording, proposals)
            if os.environ.get('DFLY2_SERVE_DEBUG') == '1':
                import json as _json
                print('DFLY2_ITER ' + _json.dumps(dict(
                    generation=self.capture.generation, real=True,
                    request_ids=list(getattr(batch, 'req_ids', [])),
                    snapshots={str(k): len(v) for k, v in self.capture.snapshots.items()},
                    sampled=sampled.tolist(), rejected=rejected.tolist(),
                    anchors=anchors.tolist(), active=active.tolist(), bonus=bonus.tolist(),
                    proposals=empty[:, :depth].tolist())), flush=True)
                n = getattr(self, '_dbg_n', 0) + 1
                self._dbg_n = n
                amax = int(anchors.max().item()) if anchors.numel() else -1
                real = getattr(self, '_dbg_real', 0)
                if n <= 3 or (real < 3 and amax >= 64) or n % 100 == 0:
                    if amax >= 64:
                        self._dbg_real = real + 1
                    import json as _json
                    l0 = layers[0]
                    print('DFLY2_SERVE ' + _json.dumps(dict(
                         n=n, real=True, generation=self.capture.generation,
                         num_reqs=int(batch.num_reqs),
                        num_tokens=int(batch.num_tokens),
                        sampled=sampled.tolist(), rejected=rejected.tolist(),
                        bonus=bonus.tolist(), anchors=anchors.tolist(), active=active.tolist(),
                        hidden_shape=list(hidden.shape),
                        hidden_absmean=round(float(hidden.float().abs().mean()), 6),
                        latent_absmean=round(float(l0.latent.float().abs().mean()), 6),
                        key_valid=round(float((l0.keys >= 0).float().mean()), 4),
                        proposals=empty[:, :depth].tolist())), flush=True)
            return empty
        finally:
            self.capture.end_step()
