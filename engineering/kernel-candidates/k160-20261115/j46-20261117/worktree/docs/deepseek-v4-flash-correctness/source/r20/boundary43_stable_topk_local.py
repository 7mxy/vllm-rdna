"""Exact cutoff repair respecting native stride-1 prefill LOCAL index output.

Score columns use packed-global [starts,ends), but native returned IDs are relative
to starts (sampler.cu vectorized_process(logits+rowStart), and AITER localization).
Do not confuse the successful zero-start diagnostic with nonzero packed ranges.
"""
import torch


@torch.no_grad()
def stabilize_indexer_topk_(logits, starts, ends, indices, row_tile=32, check_native=False):
    if logits.ndim != 2 or indices.ndim != 2 or logits.shape[0] != indices.shape[0]:
        raise ValueError('expected corresponding two-dimensional logits/indices')
    if logits.dtype != torch.float32 or indices.dtype not in (torch.int32, torch.int64):
        raise ValueError('expected original FP32 scores and signed integer local indices')
    if (starts.shape != (logits.shape[0],) or ends.shape != starts.shape
            or type(row_tile) is not int or row_tile <= 0):
        raise ValueError('invalid row ranges/tile')
    if any(t.device != logits.device for t in (starts, ends, indices)):
        raise ValueError('score/range/output devices differ')
    rows, cols = logits.shape
    topk = indices.shape[1]
    if cols >= torch.iinfo(torch.int32).max:
        raise ValueError('column count exceeds native int32 capacity')
    if not rows or not topk:
        return indices
    if not cols:
        indices.fill_(-1)
        return indices
    columns = torch.arange(cols, dtype=indices.dtype, device=logits.device).unsqueeze(0)
    sentinel = torch.iinfo(indices.dtype).max
    for first in range(0, rows, row_tile):
        last = min(first + row_tile, rows)
        scores, out = logits[first:last], indices[first:last]
        lo, hi = starts[first:last, None], ends[first:last, None]
        span = hi - lo
        valid_columns = (columns >= lo) & (columns < hi)
        valid_selected = (out >= 0) & (out < span)
        score_columns = (out.long() + lo.long()).clamp(0, cols - 1)
        selected_scores = scores.gather(1, score_columns)
        cutoff = selected_scores.masked_fill(~valid_selected, float('inf')).amin(dim=1, keepdim=True)
        selected_ties = valid_selected & (selected_scores == cutoff)
        if check_native:
            expected = span.clamp(min=0, max=topk)
            sorted_native = out.sort(dim=1).values
            duplicates = ((sorted_native[:, 1:] == sorted_native[:, :-1])
                          & (sorted_native[:, 1:] >= 0) & (sorted_native[:, 1:] < span)).any()
            illegal = ((lo < 0) | (hi < lo) | (hi > cols)).any()
            illegal |= (valid_selected.sum(dim=1, keepdim=True) != expected).any()
            illegal |= ((~valid_selected) & (out != -1)).any() | duplicates
            illegal |= (valid_columns & torch.isnan(scores)).any()
            illegal |= (((valid_columns & (scores > cutoff)).sum(dim=1, keepdim=True))
                        != ((valid_selected & (selected_scores > cutoff)).sum(dim=1, keepdim=True))).any()
            if bool(illegal):
                raise ValueError('illegal native LOCAL top-k result or valid score/range')
        all_ties = valid_columns & (scores == cutoff)
        global_tie_ids = torch.where(all_ties, columns, sentinel)
        canonical_global = global_tie_ids.topk(min(topk, cols), dim=1, largest=False, sorted=True).values
        ranks = (selected_ties.cumsum(dim=1, dtype=torch.int32) - 1).clamp_min(0).long()
        replacement_local = canonical_global.gather(1, ranks) - lo
        repaired = torch.where(selected_ties, replacement_local, out)
        repaired = torch.where(lo >= hi, -1, repaired)
        ordered = torch.where(repaired < 0, sentinel, repaired).sort(dim=1).values
        out.copy_(torch.where(ordered == sentinel, -1, ordered))
    return indices
