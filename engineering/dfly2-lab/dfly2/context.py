"""Assemble DFly2 context and eligibility from the runner's real cache groups."""

import json
import os
from typing import NamedTuple

import torch

from draft_core import compact_layer
from reuse_cache import gather_fp8_latents
from reuse_inputs import block_table_slots, select_draft_rows

_DBG = {}


class CacheGroup(NamedTuple):
    cache: torch.Tensor
    block_table: torch.Tensor  # current packed request order
    page_counts: torch.Tensor
    use_fnuz: bool = False

    def gather(self, positions):
        slots = block_table_slots(positions, self.block_table, self.cache.shape[1],
                                  self.cache.shape[0], valid_page_counts=self.page_counts)
        return gather_fp8_latents(self.cache, slots, use_fnuz=self.use_fnuz)


def assemble_step(capture, query_start, positions, sampled, rejected, hidden,
                  compressed, windows, max_model_len, *, window_size=128, alignment=1):
    """Return predecessor hidden rows and compact KV for active verified requests.

    Missing snapshots or cache pages disable drafting for that request. They
    must not be replaced with plausible-looking latent zeros and used as keys.
    """
    if len(windows) != len(capture.layers) or hidden.ndim != 2 or hidden.shape[0] != positions.numel():
        raise ValueError("incompatible DFly2 target runner metadata")
    rows = select_draft_rows(query_start, positions, sampled, rejected, max_model_len)
    batch = sampled.numel()
    batch_rows = torch.arange(batch, device=positions.device)
    anchor = rows.anchor[:, None]
    swa = anchor + torch.arange(-window_size, 0, device=positions.device)
    swa = swa.masked_fill(~rows.active[:, None] | (swa < 0), -1)
    eligible = rows.active
    contexts = []
    coverage = []
    debug = os.environ.get('DFLY2_SERVE_DEBUG') == '1'
    if debug:
        _DBG['asm_n'] = _DBG.get('asm_n', 0) + 1
        real = int(rows.anchor.max().item()) if rows.anchor.numel() else -1
        debug = (_DBG.get('asm_real', 0) < 3 and real >= 64) or _DBG['asm_n'] % 100 == 0
    for layer, window in zip(capture.layers, windows, strict=True):
        picked, found = capture.select(layer, batch_rows, rows.anchor - 1, rows.active)
        picks = picked.long().masked_fill((picked < 0) | (picked >= anchor), -1)
        global_rows, global_valid = compressed.gather(picks)
        swa_rows, swa_valid = window.gather(swa)
        eligible = eligible & found & ((picks < 0) | global_valid).all(dim=1) & ((swa < 0) | swa_valid).all(dim=1)
        contexts.append((global_rows, global_valid, swa_rows, swa_valid))
        if debug:
            coverage.append(dict(layer=int(layer), chunks=len(capture.snapshots.get(layer, [])),
                                 found=int(found.sum()),
                                 picks_valid=round(float((picks >= 0).float().mean()), 4),
                                 swa_valid=round(float(swa_valid.float().mean()), 4)))
    if debug:
        _DBG['asm_real'] = _DBG.get('asm_real', 0) + 1
        print('DFLY2_ASM ' + json.dumps(dict(
            n=_DBG['asm_n'], batch=int(batch), qstart=query_start.tolist(),
            pos=positions.tolist(), snapshots=capture.snapshots is not None,
            active=rows.active.tolist(), source=rows.source.tolist(),
            anchor=rows.anchor.tolist(), eligible=eligible.tolist(),
            coverage=coverage)), flush=True)
    source = (hidden.index_select(0, rows.source.clamp_min(0)) if hidden.shape[0]
              else hidden.new_zeros((batch, hidden.shape[1])))
    source = source.masked_fill(~eligible[:, None], 0)
    layers = [compact_layer(*fields, eligible, alignment=alignment) for fields in contexts]
    return rows.anchor.masked_fill(~eligible, -1), eligible, source, layers
