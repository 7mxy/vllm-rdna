"""Read-only existing pre-MLA hook, respecting logical nnz vs capacity."""
import hashlib
import sys

import boundary43 as b
from _b43_adapter import original
from csr_contract import consumed_extent, validate_prefix

_impl = original('boundary43_kv_capture')
capture_strides = _impl.capture_strides
capture_at = _impl.capture_at


def capture_referenced_kv(attn, query_start, query_end, kv_rows, indices, indptr, sink):
    state = b.CURRENT.get()
    if state is None or attn._debug_layer_idx != 2:
        return
    import numpy as np
    import torch
    from row_fingerprints import emit, identity
    actual_flag = sys.modules['vllm.models.deepseek_v4.amd.rdna.attention']._CANONICAL_PREFILL_INDICES
    if not actual_flag or attn.compress_ratio != 4:
        raise RuntimeError('Order correction not active on executed layer-2 consumer')
    if indices.dtype != torch.int32 or indices.ndim != 1:
        raise ValueError('Unexpected consumed CSR index dtype/shape')
    ptr = indptr.detach().cpu().tolist()
    used = consumed_extent(indices.numel(), ptr, query_end - query_start)
    # The builder returns max-capacity storage; only [0, indptr[-1]) is read.
    raw = validate_prefix(b.raw(indices[:used]), ptr, query_end - query_start,
                          kv_rows.shape[0], require_sorted=True)
    ids = np.frombuffer(raw, dtype='<i4')
    ordered_hashes, member_hashes = [], []
    for start, end in zip(ptr, ptr[1:]):
        row = ids[start:end]
        ordered_hashes.append(hashlib.sha256(memoryview(raw)[start * 4:end * 4]).digest())
        member_hashes.append(hashlib.sha256(np.sort(row).tobytes()).digest())
    unique = np.unique(ids)
    referenced = kv_rows[torch.tensor(unique.copy(), dtype=torch.long, device=kv_rows.device)]
    h = identity(2, 'consumed', query_start, query_end)
    h.update(dtype='torch.int32', shape=None, actual_canonical_flag=bool(actual_flag),
        allocated_capacity=indices.numel(), consumed_nnz=used,
        all_rows_sorted=True, invalid_indices=0, consumed_lengths=[z - a for a, z in zip(ptr, ptr[1:])],
        scale=float(attn.scale), kv_dtype=str(kv_rows.dtype), kv_workspace_shape=list(kv_rows.shape),
        kv_workspace_stride=list(kv_rows.stride()), kv_union_ids_sha256=b.digest(unique.tobytes()),
        kv_union_shape=list(referenced.shape), kv_union_sha256=b.digest(b.raw(referenced)),
        sink_dtype=str(sink.dtype), sink_shape=list(sink.shape), sink_sha256=b.digest(b.raw(sink)))
    stem = 'r%d-s%d-l2-consumed' % (state['rank'], state['step'])
    emit(stem, h, dict(consumed_order=b''.join(ordered_hashes), consumed_membership=b''.join(member_hashes)))
    old_rows = state['rows']
    try:
        state['rows'] = [row for row in old_rows if row[1] in (2051, 47201)]
        _impl.capture_referenced_kv(attn, query_start, query_end, kv_rows, indices, indptr, sink)
    finally:
        state['rows'] = old_rows
