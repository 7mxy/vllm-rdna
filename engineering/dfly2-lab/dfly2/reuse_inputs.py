"""Eager DFly2-B6 input preparation for the DeepSeek V4.1 target.

The two cache groups are intentionally kept separate: global picks address
the shared ratio-1 cache, even when they overlap the layer-local SWA window.
This module only computes addresses. It never inserts or dequantizes KV.
"""

from typing import NamedTuple

import torch


class DraftRows(NamedTuple):
    source: torch.Tensor  # -1 for inactive rows
    anchor: torch.Tensor  # logical position of the sampled bonus token
    active: torch.Tensor


def select_draft_rows(query_start, positions, sampled, rejected, max_model_len,
                      *, block_width=6):
    """Locate the last verified row in each request's packed target query."""
    if (sampled.ndim != 1 or rejected.shape != sampled.shape
            or query_start.shape != (sampled.numel() + 1,) or positions.ndim != 1):
        raise ValueError("inconsistent packed query metadata")
    if block_width < 2 or max_model_len < block_width:
        raise ValueError("invalid draft block or context limit")
    if positions.numel() == 0:
        missing = torch.full_like(sampled, -1, dtype=torch.long)
        return DraftRows(missing, missing, missing >= 0)
    first = query_start[:-1].long()
    end = query_start[1:].long()
    source = end - rejected.long() - 1
    logical = positions.index_select(0, source.clamp(0, positions.numel() - 1)).long()
    anchor = logical + 1
    active = ((sampled > 0) & (rejected >= 0) & (first >= 0)
              & (source >= first) & (end <= positions.numel())
              & (logical >= 0) & (anchor <= max_model_len - block_width))
    return DraftRows(source.masked_fill(~active, -1),
                     anchor.masked_fill(~active, -1), active)


def reuse_positions(rows, snapshot, *, window=128, topk=512):
    """Read snapshot picks and generate chronological SWA positions (:anchor)."""
    if snapshot.ndim != 2 or snapshot.shape[1] != topk or window <= 0 or topk <= 0:
        raise ValueError("invalid DFly2 context layout")
    anchor = rows.anchor[:, None]
    valid_row = rows.active & (rows.source >= 0) & (rows.source < snapshot.shape[0])
    if snapshot.shape[0]:
        picks = snapshot.index_select(0, rows.source.clamp(0, snapshot.shape[0] - 1)).long()
        picks = picks.masked_fill(~(valid_row[:, None] & (picks >= 0) & (picks < anchor)), -1)
    else:
        picks = rows.source.new_full((rows.source.numel(), topk), -1)
    swa = anchor + torch.arange(-window, 0, device=anchor.device)
    swa = swa.masked_fill(~(valid_row[:, None] & (swa >= 0)), -1)
    return picks, swa


def block_table_slots(positions, block_table, block_size, num_cache_blocks,
                      *, valid_page_counts):
    """Translate each request's logical positions to slots, or -1 if absent.

    Use the number of logically allocated pages, not the padded width of the
    table. vLLM block 0 is null, including evicted pages in SWA tables.
    """
    if (positions.ndim != 2 or block_table.ndim != 2
            or positions.shape[0] != block_table.shape[0]
            or valid_page_counts.shape != (positions.shape[0],)):
        raise ValueError("inconsistent cache block table metadata")
    if block_size <= 0 or num_cache_blocks <= 0:
        raise ValueError("invalid physical cache geometry")
    if block_table.shape[1] == 0:
        return torch.full_like(positions, -1, dtype=torch.long)
    positions = positions.long()
    pages = positions // block_size
    physical = block_table.gather(1, pages.clamp(0, block_table.shape[1] - 1)).long()
    valid = ((positions >= 0) & (pages < valid_page_counts[:, None])
             & (pages < block_table.shape[1])
             & (physical > 0) & (physical < num_cache_blocks))
    return (physical * block_size + positions.remainder(block_size)).masked_fill(~valid, -1)
