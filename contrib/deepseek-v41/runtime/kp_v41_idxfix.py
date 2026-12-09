"""Fix: V4.1 indexer DECODE logits on gfx1030 read the ROCm 16x16-tiled ("SHUFFLE") index-K cache as row-major.

Found 2026-11-21 (recall probe + capture): prefill indexer logits/top-k are exact (kp_v41_idxcap, rel err ~6e-8, top-k 100%), but
decode recall fails once >512 compressed entries exist. On gfx10x, rocm_fp8_paged_mqa_logits tries the RDNA2 HIP kernel, which only
supports 64 heads (V4.0); V4.1's indexer has 32 heads, aiter is off, so it falls to fp8_paged_mqa_logits_torch, which reshapes each
page's value bytes as [block_size, dim]. The V4.1 writer (indexer_k_norm_rope_store) and the prefill reader use the SHUFFLE layout
[block_size/16, dim/16, 16 tok, 16 dim] for block_size > 1 -> decode scored permuted keys.
This replaces the next_n == 1 torch fallback for non-C4A layers with a layout-correct version (same math: relu(k.q) * w summed over
heads, times the per-token fp32 scale; -inf beyond context). Env: DSV4_KP_IDXFIX=1 (DSV4_KP_IDXFIX_CHECK=N: compare first N calls
against a slow per-token gather reference)."""
import os, sys
import torch
import torch.nn.functional as F

_S = {'n': 0, 'checks': 0}


def _log(m):
    sys.stderr.write('[kp-v41-idxfix] %s\n' % m); sys.stderr.flush()


def _unshuffle_values(vals, block_size, dim, bt=16, ht=16):
    # vals: [P, block_size*dim] fp8 bytes in [bs/bt, dim/ht, bt, ht] order -> [P, block_size, dim]
    P = vals.shape[0]
    return vals.view(P, block_size // bt, dim // ht, bt, ht).permute(0, 1, 3, 2, 4).reshape(P, block_size, dim)


def paged_logits_shuffled(q, kv_cache, weights, context_lens, block_tables, max_model_len, fp8_dtype):
    batch_size, next_n, H, dim = q.shape
    assert next_n == 1
    block_size = kv_cache.shape[1]
    logits = torch.full([batch_size, max_model_len], float('-inf'), device=q.device, dtype=torch.float32)
    if context_lens.dim() > 1:
        context_lens = context_lens.squeeze(-1)
    flat = kv_cache.reshape(kv_cache.shape[0], block_size * (dim + 4))
    soff = block_size * dim
    for i in range(batch_size):
        seq_len = int(context_lens[i].item())
        if seq_len <= 0:
            continue
        npg = (seq_len + block_size - 1) // block_size
        cache = flat[block_tables[i, :npg].long()]
        vals = cache[:, :soff].contiguous()
        if block_size > 1:
            vals = _unshuffle_values(vals, block_size, dim)
        v = vals.reshape(npg * block_size, dim).view(fp8_dtype).to(torch.float32)
        sc = cache[:, soff:].contiguous().view(torch.float32).reshape(npg * block_size)
        s = F.relu(F.linear(v, q[i, 0].to(torch.float32)))          # [L, H]
        s = (s * weights[i][None, :]).sum(dim=1) * sc
        logits[i, :seq_len] = s[:seq_len]
    return logits


def _page_scores(q32, w32, flat, block_tables, b_pages, bs, dim, soff, fp8_dtype, nn):
    """Indexer scores for block-table pages b_pages=[p0,p1) of every request: [B, nn, (p1-p0)*bs]."""
    B = block_tables.shape[0]
    p0, p1 = b_pages
    pages = block_tables[:, p0:p1].long().clamp_min(0).reshape(-1)
    cache = flat.index_select(0, pages)
    vals = cache[:, :soff].contiguous()
    if bs > 1:
        vals = _unshuffle_values(vals, bs, dim)
    v = vals.reshape(B, (p1 - p0) * bs, dim).view(fp8_dtype).to(torch.float32)
    sc = cache[:, soff:].contiguous().view(torch.float32).reshape(B, (p1 - p0) * bs)
    t = F.relu(torch.einsum('bld,bjhd->bjlh', v, q32))                                       # [B, nn, Lc, H]
    return (t * w32).sum(-1) * sc[:, None, :]                                               # [B, nn, Lc]



def _trim_pages(P, bs, context_lens, max_model_len):
    """DSV4_KP_IDXFIX_TRIM=1 (eager only): score only the pages up to the batch's longest context instead of every page slot
    of max_model_len (decode indexer cost then scales with the real context). Returns (P_use, logits_width)."""
    if os.environ.get('DSV4_KP_IDXFIX_TRIM') != '1' or torch.cuda.is_current_stream_capturing():
        return P, max_model_len
    mx = int(context_lens.max().item())
    P_use = max(1, min(P, (mx + bs - 1) // bs))
    width = min(max_model_len, max(P_use * bs, int(os.environ.get('DSV4_KP_IDXFIX_TRIM_MIN', '8192'))))
    P_use = min(P, max(P_use, (width + bs - 1) // bs))
    return P_use, width

def _chunk_pages(P, bs):
    """Page ranges: one range (unchanged numerics) up to DSV4_KP_IDXFIX_CHUNK_MIN positions, else fixed-size chunks."""
    if P * bs <= int(os.environ.get('DSV4_KP_IDXFIX_CHUNK_MIN', '65536')):
        return [(0, P)]
    cp = max(1, int(os.environ.get('DSV4_KP_IDXFIX_CHUNK', '16384')) // bs)
    return [(p, min(P, p + cp)) for p in range(0, P, cp)]


def paged_logits_shuffled_vec(q, kv_cache, weights, context_lens, block_tables, max_model_len, fp8_dtype):
    """Sync-free, batch-vectorised version (graph-capturable): scores every page slot of the block table, masks >= context.
    Long max lengths are scored in fixed page chunks (bounded fp32 temporaries; deterministic)."""
    B, next_n, H, dim = q.shape
    bs = kv_cache.shape[1]
    P = min(block_tables.shape[1], (max_model_len + bs - 1) // bs)
    if context_lens.dim() > 1:
        context_lens = context_lens.squeeze(-1)
    flat = kv_cache.reshape(kv_cache.shape[0], bs * (dim + 4))
    soff = bs * dim
    P, max_model_len = _trim_pages(P, bs, context_lens, max_model_len)
    q32 = q[:, :1].to(torch.float32)
    w32 = weights.to(torch.float32).view(B, 1, 1, H)
    parts = [_page_scores(q32, w32, flat, block_tables, r, bs, dim, soff, fp8_dtype, 1) for r in _chunk_pages(P, bs)]
    s = (parts[0] if len(parts) == 1 else torch.cat(parts, dim=2))[:, 0]                    # [B, P*bs]
    pos = torch.arange(P * bs, device=q.device)[None, :]
    s = torch.where(pos < context_lens.to(pos.dtype)[:, None], s, torch.full_like(s, float('-inf')))
    logits = torch.full([B, max_model_len], float('-inf'), device=q.device, dtype=torch.float32)
    n = min(P * bs, max_model_len)
    logits[:, :n] = s[:, :n]
    return logits


def paged_logits_shuffled_vec_nn(q, kv_cache, weights, context_lens, block_tables, max_model_len, fp8_dtype):
    """next_n >= 1 (DSpark verify) version: row b*next_n+j may attend keys k <= q_offset[b, j] (and < context limit), matching
    fp8_paged_mqa_logits_torch: scalar context per request -> q_offset = ctx - next_n + j; per-row 2-D context -> q_offset = ctx_row - 1.
    Long max lengths are scored in fixed page chunks (bounded fp32 temporaries; deterministic)."""
    B, nn, H, dim = q.shape
    bs = kv_cache.shape[1]
    P = min(block_tables.shape[1], (max_model_len + bs - 1) // bs)
    flat = kv_cache.reshape(kv_cache.shape[0], bs * (dim + 4))
    soff = bs * dim
    P, max_model_len = _trim_pages(P, bs, context_lens, max_model_len)
    q32 = q.to(torch.float32)
    w32 = weights.to(torch.float32).view(B, nn, 1, H)
    parts = [_page_scores(q32, w32, flat, block_tables, r, bs, dim, soff, fp8_dtype, nn) for r in _chunk_pages(P, bs)]
    s = parts[0] if len(parts) == 1 else torch.cat(parts, dim=2)                              # [B, nn, P*bs]
    if context_lens.dim() > 1 and context_lens.shape[-1] == nn:
        lim = context_lens.to(torch.int64); qoff = lim - 1
    else:
        c = context_lens.reshape(-1).to(torch.int64)
        lim = c[:, None].expand(B, nn); qoff = c[:, None] - nn + torch.arange(nn, device=q.device)[None, :]
    pos = torch.arange(P * bs, device=q.device)[None, None, :]
    ok = (pos < lim[:, :, None]) & (pos <= qoff[:, :, None])
    s = torch.where(ok, s, torch.full_like(s, float('-inf')))
    logits = torch.full([B * nn, max_model_len], float('-inf'), device=q.device, dtype=torch.float32)
    n = min(P * bs, max_model_len)
    logits[:, :n] = s.reshape(B * nn, -1)[:, :n]
    return logits



_K = {'lib': None, 'checks': 0}


def _kernel_logits(q, kv_cache, weights, context_lens, block_tables, max_model_len):
    """kp_idx HIP kernel (DSV4_KP_IDXK=<.so>): same math/mask as the torch vec paths, O(1) extra memory, fixed sum order."""
    B, nn, H, dim = q.shape
    bs = kv_cache.shape[1]
    P = min(block_tables.shape[1], (max_model_len + bs - 1) // bs)
    P, max_model_len = _trim_pages(P, bs, context_lens, max_model_len)
    flat = kv_cache.reshape(kv_cache.shape[0], bs * (dim + 4))
    if nn > 1 and context_lens.dim() > 1 and context_lens.shape[-1] == nn:
        lim = context_lens.to(torch.int64).reshape(-1); qoff = lim - 1
    elif nn > 1:
        c = context_lens.reshape(-1).to(torch.int64)
        lim = c[:, None].expand(B, nn).reshape(-1)
        qoff = (c[:, None] - nn + torch.arange(nn, device=q.device)[None, :]).reshape(-1)
    else:
        lim = (context_lens.squeeze(-1) if context_lens.dim() > 1 else context_lens).to(torch.int64).reshape(-1)
        qoff = torch.full_like(lim, 1 << 62)
    w = weights.to(torch.float32).reshape(B * nn, H).contiguous()
    bt = block_tables if block_tables.dtype == torch.int32 else block_tables.to(torch.int32)
    return torch.ops.kp_idx.paged_logits(q.contiguous().view(torch.uint8), flat.contiguous(), w, bt, lim.contiguous(), qoff.contiguous(),
                                         int(P), int(max_model_len))

def install(mod):
    orig = mod.rocm_fp8_paged_mqa_logits
    fp8 = getattr(mod, 'FP8_DTYPE', torch.float8_e4m3fn)

    def fixed(q_fp8, kv_cache_fp8, weights, context_lens, block_tables, schedule_metadata, max_model_len, *, compress_ratio=1):
        if (getattr(mod, '_ON_GFX10X', False) and not mod._indexer_k_is_c4a_block_flat(compress_ratio)
                and kv_cache_fp8.shape[1] > 1):
            r = mod._rdna_fp8_paged_mqa_logits(q_fp8, kv_cache_fp8, weights, context_lens, block_tables, max_model_len, block_flat=False)
            if r is None:
                kv = kv_cache_fp8.squeeze(-2) if kv_cache_fp8.dim() == 4 else kv_cache_fp8
                if q_fp8.shape[1] > 1:
                    fn = paged_logits_shuffled_vec_nn
                else:
                    fn = paged_logits_shuffled_vec if os.environ.get('DSV4_KP_IDXFIX_VEC', '1') == '1' else paged_logits_shuffled
                if _K['lib'] is None and os.environ.get('DSV4_KP_IDXK'):
                    torch.ops.load_library(os.environ['DSV4_KP_IDXK']); _K['lib'] = os.environ['DSV4_KP_IDXK']; _log('kp_idx kernel loaded')
                if _K['lib'] and q_fp8.shape[3] == 128 and q_fp8.shape[2] in (32, 64):
                    out = _kernel_logits(q_fp8, kv, weights, context_lens, block_tables, max_model_len)
                    if _K['checks'] < int(os.environ.get('DSV4_KP_IDXK_CHECK', '6')) and not torch.cuda.is_current_stream_capturing() \
                            and q_fp8.shape[0] * kv.shape[1] * min(block_tables.shape[1], (max_model_len + kv.shape[1] - 1) // kv.shape[1]) <= (1 << 17):
                        _K['checks'] += 1
                        ref = fn(q_fp8, kv, weights, context_lens, block_tables, max_model_len, fp8)
                        fin = torch.isfinite(ref)
                        same_mask = bool(torch.equal(fin, torch.isfinite(out)))
                        d = ((out - ref).abs()[fin].max().item() if fin.any() else 0.0); mag = (ref.abs()[fin].max().item() if fin.any() else 0.0)
                        ok = same_mask and d <= 1e-4 * max(mag, 1.0)
                        _log('kp_idx check #%d shape %s mask_same %s maxdiff %.3e (mag %.3e) -> %s' % (_K['checks'], tuple(q_fp8.shape), same_mask, d, mag, 'OK' if ok else 'MISMATCH'))
                        if not ok:
                            raise RuntimeError('kp_idx kernel differs from the torch indexer path')
                else:
                    out = fn(q_fp8, kv, weights, context_lens, block_tables, max_model_len, fp8)
                if _S['n'] == 0:
                    _log('first decode indexer call on the SHUFFLE-aware torch path (heads=%d, block=%d, ratio=%d)' % (
                        q_fp8.shape[2], kv.shape[1], compress_ratio))
                _S['n'] += 1
                return out
            return r
        return orig(q_fp8, kv_cache_fp8, weights, context_lens, block_tables, schedule_metadata, max_model_len, compress_ratio=compress_ratio)
    mod.rocm_fp8_paged_mqa_logits = fixed
    _log('installed on %s' % mod.__name__)
