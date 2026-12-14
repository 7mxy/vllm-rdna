"""Lab-only native fixed-split sparse-MLA decode for wide verification.

The production `sparse_mla_decode_rdna2` derives its split-KV count from the
total decode batch B:

    num_splits = max(1, min(32, 288 // (B * (H / HEADS_PER_CTA))))

so the same causal row is reduced in a different order as the verification
width changes (B=4 -> 4 splits, B=6 -> 3, B=8 -> 2).  The chunk overlay
(`rdna2_attn_chunk.py`) avoids that by re-launching the production kernel in
<=4-row chunks, which is exact but costs extra launches.

This overlay instead calls the isolated `kp_attn` extension (a byte-identical
copy of the production decode kernel: only the `forced_splits` argument and the
absent prefill section differ) with `forced_splits = DFLY2_ATTN_NATIVE_SPLITS`
(default 4).  With a fixed split count each causal row is partitioned into the
same `num_splits` ranges and reduced in the same `s = 0..num_splits-1` order as
the historical B=4 path, in a single launch, with no padding.

Batches of <= `DFLY2_ATTN_NATIVE_MIN` rows are passed through to the
production op unchanged, so the existing depth-3 / C1 path is preserved
bit-for-bit.  This is a lab candidate only; it is never installed unless
`DFLY2_ATTN_NATIVE=1` is set by the guarded launcher.
"""

import functools
import os

import torch

_MIN = int(os.environ.get('DFLY2_ATTN_NATIVE_MIN', '4') or 0)
_SPLITS = int(os.environ.get('DFLY2_ATTN_NATIVE_SPLITS', '4') or 0)
_LIB = os.environ.get('DFLY2_ATTN_NATIVE_LIB', '')
_MARK = '_dfly2_attn_native'

_LOADED = False
_ORIGINAL = None
_CHECK = os.environ.get('DFLY2_ATTN_NATIVE_CHECK', '') == '1'
_CHECKED = [0]
_LOG = os.environ.get('DFLY2_ATTN_NATIVE_LOG', '')
_LOGGED = [0]


def _log_once(B, H):
    if not _LOG or _LOGGED[0] >= 40:
        return
    _LOGGED[0] += 1
    try:
        _ensure_op()
        auto = int(torch.ops.kp_attn.default_splits(min(B, 4), H))
        with open(_LOG, 'a') as f:
            f.write(f'B={B} H={H} forced={_SPLITS} auto_w4={auto}\n')
    except Exception as exc:  # never affect serving
        with open(_LOG, 'a') as f:
            f.write(f'log-error {exc}\n')


def _ensure_op():
    global _LOADED
    if _LOADED:
        return
    if not _LIB:
        raise RuntimeError('DFLY2_ATTN_NATIVE_LIB is not set')
    if not hasattr(torch.ops, 'kp_attn') or not hasattr(torch.ops.kp_attn, 'decode'):
        torch.ops.load_library(_LIB)
    if not hasattr(torch.ops.kp_attn, 'decode'):
        raise RuntimeError(f'kp_attn::decode not registered from {_LIB}')
    _LOADED = True


def _native_call(q, kv_cache, swa_k_cache, swa_only, topk_ragged_indices,
                 topk_ragged_indptr, swa_ragged_indices, swa_ragged_indptr,
                 attn_sink, scale, output):
    # Mirror `_hip_sparse_attn_decode` exactly, only swapping the op and
    # appending the explicit split count.
    if q.dtype not in (torch.float16, torch.bfloat16):
        q = q.to(output.dtype)
    B, H, D = q.shape
    _log_once(B, H)
    main_block_size = swa_k_cache.size(1)
    main_num_rows = swa_k_cache.size(0) * main_block_size

    if swa_only:
        extra_cache = torch.empty(0, device=q.device, dtype=torch.uint8)
        extra_indices = torch.empty(0, device=q.device, dtype=torch.int32)
        extra_indptr = torch.zeros(B + 1, device=q.device, dtype=torch.int32)
        extra_block_size = 0
        extra_num_rows = 0
    else:
        if kv_cache is None or topk_ragged_indices is None or topk_ragged_indptr is None:
            raise RuntimeError('native sparse MLA needs kv_cache/topk when not swa_only')
        extra_cache = kv_cache
        extra_indices = topk_ragged_indices
        extra_indptr = topk_ragged_indptr
        extra_block_size = kv_cache.size(1)
        extra_num_rows = kv_cache.size(0) * extra_block_size

    if attn_sink is None:
        sink = torch.empty(0, device=q.device, dtype=torch.float32)
    else:
        sink = attn_sink[:H].to(torch.float32).contiguous()

    direct = output.dtype == q.dtype and output.stride(-1) == 1
    out = output if direct else torch.empty_like(q)
    _ensure_op()
    # Reproduce the proven chunked geometry exactly: the chunk overlay always
    # calls the production kernel with B<=4 rows, so every real row uses the
    # production split count for a 4-row batch at THIS head count. At H=16
    # (64 heads / TP4) that is 18 splits, not 4; compute it dynamically.
    if _SPLITS > 0:
        forced = _SPLITS
    else:
        forced = int(torch.ops.kp_attn.default_splits(min(B, 4), H))
    torch.ops.kp_attn.decode(
        q,
        swa_k_cache,
        swa_ragged_indices.to(torch.int32).contiguous(),
        swa_ragged_indptr.to(torch.int32).contiguous(),
        extra_cache,
        extra_indices.to(torch.int32).contiguous(),
        extra_indptr.to(torch.int32).contiguous(),
        main_block_size,
        main_num_rows,
        extra_block_size,
        extra_num_rows,
        float(scale),
        sink,
        out,
        forced,
    )
    _check_once(out, q, kv_cache, swa_k_cache, swa_only, topk_ragged_indices,
                topk_ragged_indptr, swa_ragged_indices, swa_ragged_indptr,
                attn_sink, scale, forced)
    if not direct:
        output.copy_(out)


def _chunked_into(out_b, q, kv_cache, swa_k_cache, swa_only, topk_ragged_indices,
                  topk_ragged_indptr, swa_ragged_indices, swa_ragged_indptr,
                  attn_sink, scale):
    B = q.shape[0]
    for start in range(0, B, 4):
        end = min(start + 4, B)
        real = end - start
        si = swa_ragged_indices
        sp = swa_ragged_indptr[start:end + 1]
        ti = topk_ragged_indices
        tp = None if topk_ragged_indptr is None else topk_ragged_indptr[start:end + 1]
        qc = q[start:end]
        oc = out_b[start:end]
        if real < 4:
            pad = 4 - real
            qc = torch.cat((qc, q[end - 1:end].expand(pad, *q.shape[1:])), 0)
            sp = torch.cat((sp, sp[-1:].expand(pad)), 0)
            if tp is not None:
                tp = torch.cat((tp, tp[-1:].expand(pad)), 0)
            oc = torch.empty((4,) + tuple(out_b.shape[1:]), dtype=out_b.dtype,
                             device=out_b.device)
        _ORIGINAL(qc, kv_cache, swa_k_cache, swa_only, ti, tp, si, sp,
                  attn_sink, scale, oc)
        if real < 4:
            out_b[start:end].copy_(oc[:real])


def _check_once(out, q, kv_cache, swa_k_cache, swa_only, topk_ragged_indices,
                topk_ragged_indptr, swa_ragged_indices, swa_ragged_indptr,
                attn_sink, scale, forced):
    if not _CHECK or not _LOG:
        return
    if _CHECKED[0]:
        return
    _CHECKED[0] = 1
    try:
        with open(_LOG, 'a') as f:
            f.write(f'CHECK enter B={q.shape[0]} H={q.shape[1]} forced={forced} '
                    f'orig={_ORIGINAL is not None}\n')
        out_b = torch.empty_like(q)
        _chunked_into(out_b, q, kv_cache, swa_k_cache, swa_only,
                      topk_ragged_indices, topk_ragged_indptr,
                      swa_ragged_indices, swa_ragged_indptr, attn_sink, scale)
        a = out.reshape(-1).contiguous().view(torch.uint8)
        b = out_b.reshape(-1).contiguous().view(torch.uint8)
        same = torch.equal(a, b)
        err = (out.float() - out_b.float()).abs()
        with open(_LOG, 'a') as f:
            f.write(f'CHECK native_vs_chunk identical={same} '
                    f'maxabs={float(err.max()) if err.numel() else 0} B={q.shape[0]}\n')
    except Exception as exc:  # never affect serving
        with open(_LOG, 'a') as f:
            f.write(f'CHECK-error {exc}\n')


def install(module):
    global _ORIGINAL
    if _MIN <= 0 or not hasattr(module, '_hip_sparse_attn_decode'):
        return False
    original = module._hip_sparse_attn_decode
    if getattr(original, _MARK, False):
        return False
    _ORIGINAL = original

    @functools.wraps(original)
    def native(q, kv_cache, swa_k_cache, swa_only, topk_ragged_indices,
               topk_ragged_indptr, swa_ragged_indices, swa_ragged_indptr,
               attn_sink, scale, output):
        B = q.shape[0]
        if B <= _MIN:
            return original(q, kv_cache, swa_k_cache, swa_only,
                            topk_ragged_indices, topk_ragged_indptr,
                            swa_ragged_indices, swa_ragged_indptr,
                            attn_sink, scale, output)
        return _native_call(q, kv_cache, swa_k_cache, swa_only,
                            topk_ragged_indices, topk_ragged_indptr,
                            swa_ragged_indices, swa_ragged_indptr,
                            attn_sink, scale, output)

    setattr(native, _MARK, True)
    module._hip_sparse_attn_decode = native
    return True
