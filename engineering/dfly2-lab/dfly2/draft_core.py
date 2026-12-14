"""Eager DFly2-B6 forward over compact target KV, independent of the runner."""

import os
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


_TIMING = {'calls': 0, 'mtp': 0.0, 'backbone': 0.0, 'correction': 0.0,
           'head': 0.0, 'total': 0.0}


def _timing_enabled():
    return os.environ.get('DFLY2_TIME') == '1'


class CompactLayer(NamedTuple):
    latent: torch.Tensor
    keys: torch.Tensor
    correction_keys: torch.Tensor


def compact_layer(global_rows, global_valid, swa_rows, swa_valid, active,
                  *, block_size=6, alignment=1):
    """List global, SWA and noncausal block keys in AngelSpec reduction order."""
    if (global_rows.ndim != 3 or swa_rows.ndim != 3
            or global_rows.shape[0] != swa_rows.shape[0]
            or global_rows.shape[2] != swa_rows.shape[2]
            or global_rows.shape[:2] != global_valid.shape
            or swa_rows.shape[:2] != swa_valid.shape
            or active.shape != (global_rows.shape[0],) or block_size < 2 or alignment < 1):
        raise ValueError("inconsistent compact DFly2 context")
    latent = torch.cat((global_rows, swa_rows), dim=1)
    valid = torch.cat((global_valid, swa_valid), dim=1) & active[:, None]
    batch, context_len = valid.shape
    block_keys = torch.arange(context_len, context_len + block_size,
                              dtype=torch.int32, device=latent.device).expand(batch, -1)
    context_keys = torch.arange(context_len, dtype=torch.int32, device=latent.device).expand(batch, -1)
    context_keys = context_keys.masked_fill(~valid, -1)
    block_keys = block_keys.masked_fill(~active[:, None], -1)
    keys = torch.cat((context_keys, block_keys), dim=1)
    pad = -keys.shape[-1] % alignment
    keys = F.pad(keys, (0, pad), value=-1)[:, None, :].expand(-1, block_size, -1).contiguous()
    return CompactLayer(latent, keys, keys.masked_fill(keys >= context_len, -1))


class DFly2Core(nn.Module):
    """Run a loaded AngelSpec-compatible backbone and greedy sequential head.

    The target verifier remains responsible for acceptance and stopping. The six
    backbone slots are always present (trained noncausal block), even at lower
    proposal depths. `pick_tokens`, when supplied, is the vocab-parallel argmax
    over the shared target head; otherwise `head` returns full logits.
    """

    block_size = 6

    def __init__(self, model, head=None, *, pick_tokens=None, mask_token_id=128799,
                 correction_source=-1, slot_correction=False, early_term_threshold=None):
        super().__init__()
        if (head is None) == (pick_tokens is None):
            raise ValueError("choose exactly one DFly2 head interface")
        if early_term_threshold is not None and not 0.0 < early_term_threshold <= 1.0:
            raise ValueError("early_term_threshold must be in (0, 1]")
        self.model = model
        self.head = head
        self.pick_tokens = pick_tokens
        self.mask_token_id = mask_token_id
        self.correction_source = correction_source
        self.slot_correction = slot_correction
        self.early_term_threshold = early_term_threshold

    @torch.no_grad()
    def forward(self, bonus, anchors, active, normalized_hidden, layers, *, depth=5,
                confidence=None, early_term_threshold=None):
        if not 1 <= depth < self.block_size:
            raise ValueError("DFly2-B6 proposal depth must be 1..5")
        if (bonus.ndim != 1 or anchors.shape != bonus.shape or active.shape != bonus.shape
                or normalized_hidden.ndim != 2 or normalized_hidden.shape[0] != bonus.numel()
                or len(layers) != len(self.model.layers)):
            raise ValueError(
                "inconsistent DFly2 batch: bonus%s anchors%s active%s hidden%s layers=%d model_layers=%d"
                % (tuple(bonus.shape), tuple(anchors.shape), tuple(active.shape),
                   tuple(normalized_hidden.shape), len(layers), len(self.model.layers)))
        threshold = (self.early_term_threshold if early_term_threshold is None
                     else early_term_threshold)
        if threshold is not None and not 0.0 < threshold <= 1.0:
            raise ValueError("early_term_threshold must be in (0, 1]")
        # Per-request continuation, never a batch-wide AND. Confidence is only
        # available when the adaptive head returns (token, probability); a
        # fixed-depth arm therefore keeps the original loop untouched.
        early = threshold is not None and confidence is not None
        continuing = active.clone() if early else None
        survival = torch.ones_like(anchors, dtype=torch.float32) if early else None
        timed = _timing_enabled()
        if timed:
            start = torch.cuda.Event(enable_timing=True)
            after_mtp = torch.cuda.Event(enable_timing=True)
            after_backbone = torch.cuda.Event(enable_timing=True)
            total = torch.cuda.Event(enable_timing=True)
            start.record()
        slots = torch.arange(self.block_size, device=bonus.device)
        positions = anchors.masked_fill(~active, 0)[:, None] + slots
        bonus = bonus.long().masked_fill(~active, self.mask_token_id)
        ids = torch.where(slots == 0, bonus[:, None], self.mask_token_id)
        noise = self.model.embed_tokens(ids)
        anchor_embedding = noise[:, :1]
        prev_hidden = normalized_hidden.masked_fill(~active[:, None], 0)
        delta = self.model.mtp_fusion(noise[:, :1], prev_hidden[:, None], self.block_size)
        noise = noise + delta[:, 0].masked_fill(~active[:, None, None], 0)
        if timed:
            after_mtp.record()
        hidden = self.model(
            draft_input_ids=None, context_feature=None, draft_position_ids=positions,
            context_position_ids=None, noise_embedding=noise,
            sparse_kv_indices=[x.keys for x in layers], context_latents=[x.latent for x in layers],
        )
        if timed:
            after_backbone.record()
        correction_layer = layers[self.correction_source]
        context = {"latent": correction_layer.latent, "indices": correction_layer.correction_keys,
                   "position_ids": positions, "block_size": self.block_size}
        if self.slot_correction:
            from slot_correction import GatedSlotCorrection
            state = GatedSlotCorrection(self.model.hidden_correction, hidden, anchor_embedding, context)
            embedding = anchor_embedding
        else:
            prev = torch.full_like(ids, self.mask_token_id)
            prev[:, :2] = bonus[:, None]
        proposals = []
        slot_events = []
        for slot in range(1, depth + 1):
            # Correction uses gated causal keys over the whole block. Later
            # placeholders cannot affect this slot; retain the reference shape.
            if timed:
                slot_start = torch.cuda.Event(enable_timing=True)
                slot_mid = torch.cuda.Event(enable_timing=True)
                slot_end = torch.cuda.Event(enable_timing=True)
                slot_start.record()
            if self.slot_correction:
                row = state.step(slot, embedding)
            else:
                corrected = self.model.hidden_correction(hidden, self.model.embed_tokens(prev), context=context)
                row = corrected[:, slot].contiguous()
            if timed:
                slot_mid.record()
            keep_now = continuing if early else active
            token = (self.pick_tokens(row) if self.pick_tokens is not None
                     else self.head(row).argmax(dim=-1))
            if isinstance(token, tuple):
                token, prob = token
                if confidence is not None:
                    confidence[:, slot - 1].copy_(prob.masked_fill(~keep_now, 0))
                if early:
                    # Per-request survival S_k = prod_{j<=k} conf_j. Requests
                    # below the threshold stop after this slot; the others
                    # continue. This is NOT calibrated acceptance.
                    survival = survival * prob.float().masked_fill(~keep_now, 1.0)
                    continuing = continuing & (survival >= threshold)
            elif confidence is not None:
                raise RuntimeError('adaptive proposal requires projection probabilities')
            if timed:
                slot_end.record()
                slot_events.append((slot_start, slot_mid, slot_end))
            proposals.append(token.masked_fill(~keep_now, -1))
            if slot < depth:
                if early and not bool(continuing.any()):
                    # No active request needs another slot; leave the rest -1.
                    break
                next_mask = (~active | ~continuing) if early else ~active
                next_input = token.masked_fill(next_mask, self.mask_token_id)
                if self.slot_correction:
                    embedding = self.model.embed_tokens(next_input[:, None])
                else:
                    prev[:, slot + 1] = next_input
        while len(proposals) < depth:
            # Trailing slots skipped by early termination stay -1 placeholders,
            # exactly the adapter/verifier contract for an unadmitted draft.
            proposals.append(torch.full((bonus.shape[0],), -1, dtype=torch.long,
                                        device=bonus.device))
        if timed:
            total.record()
            torch.cuda.synchronize()
            for slot_start, slot_mid, slot_end in slot_events:
                _TIMING['correction'] += slot_start.elapsed_time(slot_mid)
                _TIMING['head'] += slot_mid.elapsed_time(slot_end)
            _TIMING['calls'] += 1
            _TIMING['mtp'] += start.elapsed_time(after_mtp)
            _TIMING['backbone'] += after_mtp.elapsed_time(after_backbone)
            _TIMING['total'] += start.elapsed_time(total)
            if _TIMING['calls'] % 20 == 0:
                n = _TIMING['calls']
                print('[dfly2-time] calls=%d mtp=%.2f backbone=%.2f '
                      'correction=%.2f head=%.2f total=%.2f ms' % (
                          n, _TIMING['mtp'] / n, _TIMING['backbone'] / n,
                          _TIMING['correction'] / n, _TIMING['head'] / n,
                          _TIMING['total'] / n), flush=True)
        return torch.stack(proposals, dim=1)
