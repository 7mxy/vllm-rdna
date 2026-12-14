"""Lab-only exactness fix: make RDNA2 sparse-MLA decode geometry width-invariant.

`sparse_mla_decode_rdna2` chooses its split-KV count from the *total* number of
decode rows B:

    num_splits = max(1, min(32, 288 // (B * (H / HEADS_PER_CTA))))

so the same causal row is reduced in a different order when the verification
width changes (B=4 depth-3 -> 4 splits; B=6 depth-5 -> 3 splits). That is a
bitwise divergence in the target path, not a drafter effect.

This overlay calls the same validated HIP kernel with at most CHUNK rows per
launch and pads a short tail with empty-range rows, so every real row is
reduced with the historical depth-3 geometry (B=4 -> 4 splits). The kernel is
row-independent given its own `indptr` range, so each row's output depends only
on (q_row, KV, top-k indices, 4 splits) and not on the batch width. B <= CHUNK
is passed through unchanged, preserving the existing depth-3/C1 path exactly.

No host sync: `indptr` slices keep absolute offsets and the full `indices`
array is passed through, so `indices[indptr[q] + k]` stays valid inside each
chunk. Padded tail rows get an empty range and their outputs are discarded.
"""

import functools
import os

import torch

CHUNK = int(os.environ.get('DFLY2_ATTN_CHUNK_ROWS', '4') or 0)
_MARK = '_dfly2_attn_chunk'


def _slice(indices, indptr, start, end):
    if indices is None or indptr is None:
        return indices, indptr
    if indptr.numel() < end + 1:
        raise RuntimeError('invalid ragged indptr for chunked attention')
    # Keep absolute offsets; the kernel only reads indptr[q] / indptr[q+1]
    # and indexes the full, unsliced `indices` array with them.
    return indices, indptr[start:end + 1]


def _pad_indptr(indptr, pad):
    """Append `pad` empty ranges at the tail: [.., end, end, ..., end]."""
    return torch.cat((indptr, indptr[-1:].expand(pad)), 0)


def install(module):
    if CHUNK <= 1 or not hasattr(module, '_hip_sparse_attn_decode'):
        return False
    original = module._hip_sparse_attn_decode
    if getattr(original, _MARK, False):
        return False

    @functools.wraps(original)
    def chunked(q, kv_cache, swa_k_cache, swa_only, topk_ragged_indices,
                topk_ragged_indptr, swa_ragged_indices, swa_ragged_indptr,
                attn_sink, scale, output):
        B = q.shape[0]
        if B <= CHUNK:
            return original(q, kv_cache, swa_k_cache, swa_only,
                            topk_ragged_indices, topk_ragged_indptr,
                            swa_ragged_indices, swa_ragged_indptr,
                            attn_sink, scale, output)
        if (swa_ragged_indptr is None or swa_ragged_indptr.numel() != B + 1):
            raise RuntimeError('chunked attention requires swa indptr [B+1]')
        if topk_ragged_indptr is not None and topk_ragged_indptr.numel() != B + 1:
            raise RuntimeError('chunked attention requires topk indptr [B+1]')
        for start in range(0, B, CHUNK):
            end = min(start + CHUNK, B)
            real = end - start
            si, sp = _slice(swa_ragged_indices, swa_ragged_indptr, start, end)
            ti, tp = _slice(topk_ragged_indices, topk_ragged_indptr, start, end)
            qc = q[start:end]
            oc = None if output is None else output[start:end]
            if real < CHUNK:
                pad = CHUNK - real
                qc = torch.cat((qc, q[end - 1:end].expand(pad, *q.shape[1:])), 0)
                sp = _pad_indptr(sp, pad)
                if tp is not None:
                    tp = _pad_indptr(tp, pad)
                if output is not None:
                    oc = torch.empty((CHUNK,) + tuple(output.shape[1:]),
                                     dtype=output.dtype, device=output.device)
            original(qc, kv_cache, swa_k_cache, swa_only,
                     ti, tp, si, sp, attn_sink, scale, oc)
            if real < CHUNK and output is not None:
                output[start:end].copy_(oc[:real])

    setattr(chunked, _MARK, True)
    module._hip_sparse_attn_decode = chunked
    return True
