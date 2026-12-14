"""Decode expert balancing v2 (DSV4_KP_IQ_DECBAL2=1): bit-exact vs the unbalanced reference.

Reference (cand3) per MoE layer: rank r computes the routes of the experts it owns, forms
    P_r[t] = BF16( sum_k down_r[t, k] )   (fp32 torch sum over top-k; down_r = BF16 route row if owned by r else +0)
and the ordered gred all-reduce returns ((P_0 + P_1) + P_2) + P_3.
v2 keeps every P_r bit-identical while moving work:
  1. live residency: once per step (first eligible layer) every rank contributes its emap pool (VRAM-resident mask, all
     layers) to an exact in-graph all-reduce -> all ranks plan from the same live LFU state;
  2. plan (identical on every rank): up to K experts that are COLD in their owner's live state move from the busiest to
     the least busy rank (integer costs, deterministic tie-breaks). Every route is computed exactly once;
  3. the borrower computes the moved expert's route rows (same weight bytes from the owner's host pool, same kernel ->
     same bits) and sends them back in X[K*T, H] (BF16): its slots hold the rows, every other rank writes -0.0, the
     IEEE additive identity, so the ordered all-reduce returns the rows bit for bit (incl. signed zeros);
  4. the owner merges the returned rows into its own route rows; borrowed rows are zeroed (+0) in the borrower's own
     partial -> each rank's down_r, hence P_r and the final reduce, equal the reference.
This module holds the torch reference implementation (CPU-testable) and the glue; the kp_iq k22 kernels
(decbal_plan / decbal_pack / decbal_merge) implement the same contract and are checked against it.
Env: DSV4_KP_DECBAL2_K (2), DSV4_KP_DECBAL2_COST "hot,cold,row" integer units (4,148,1).
"""
import os, sys
import torch

NEG0 = -0.0


def _log(m):
    sys.stderr.write('[kp-v41-decbal2] %s\n' % m); sys.stderr.flush()


def costs():
    c = [int(x) for x in os.environ.get('DSV4_KP_DECBAL2_COST', '4,148,1').split(',')]
    assert len(c) == 3 and min(c) >= 0
    return c


def plan_ref(ids, own, hot, K, cost):
    """ids int[nR] (-1 = no route), own int[n_glob] owner rank, hot bool[n_glob] (live VRAM residency on the owner).
    -> comp int64[n_glob] (rank that computes each expert), mv int64[K] (moved expert or -1), mto int64[K]."""
    c_hot, c_cold, c_row = cost
    n_glob = own.numel()
    ids = ids.reshape(-1).long().cpu(); own = own.long().cpu(); hot = hot.bool().cpu()
    cnt = torch.zeros(n_glob, dtype=torch.int64)
    v = ids[ids >= 0]
    cnt.index_add_(0, v, torch.ones_like(v))
    pres = cnt > 0
    w = torch.where(hot, c_hot, c_cold) + c_row * cnt
    load = [int(w[pres & (own == r)].sum()) for r in range(4)]
    comp = own.clone()
    mv = [-1] * K; mto = [-1] * K
    for m in range(K):
        a = max(range(4), key=lambda r: (load[r], -r))          # busiest, lowest rank on ties
        b = min(range(4), key=lambda r: (load[r], r))           # least busy, lowest rank on ties
        cand = (pres & (comp == a) & (own == a) & ~hot).nonzero().flatten().tolist()
        if not cand:
            break
        g = max(cand, key=lambda x: (int(cnt[x]), x))           # most routes, highest id on ties
        wg = c_cold + c_row * int(cnt[g])
        if load[a] - load[b] <= wg:                             # move only if it lowers the maximum
            break
        comp[g] = b; load[a] -= wg; load[b] += wg; mv[m] = g; mto[m] = b
    return comp, torch.tensor(mv), torch.tensor(mto)


def routes_ref(ids, own, comp, mv, mto, me, T, topk):
    """Per-route tables for rank me (route i = token i // topk, slot k = i % topk).
    rsrc[i]: -2 -> +0 in my partial (not originally mine), -1 -> keep my row, s >= 0 -> take X[s] (moved away, returned).
    src[s] (s = m*T + t): route index whose row I send in slot s (I borrowed mv[m]), else -1.
    compute[i]: True if I compute route i."""
    ids = ids.reshape(-1).long().cpu()
    nR = ids.numel(); K = mv.numel()
    rsrc = torch.full((nR,), -2, dtype=torch.int64)
    src = torch.full((K * T,), -1, dtype=torch.int64)
    compute = torch.zeros(nR, dtype=torch.bool)
    slot_of = {int(g): m for m, g in enumerate(mv.tolist()) if g >= 0}
    for i in range(nR):
        g = int(ids[i])
        if g < 0:
            continue
        t = i // topk
        compute[i] = int(comp[g]) == me
        if int(own[g]) == me:
            rsrc[i] = slot_of[g] * T + t if g in slot_of else -1
        if g in slot_of and int(mto[slot_of[g]]) == me:
            src[slot_of[g] * T + t] = i
    return rsrc, src, compute


def pack(down, src, H):
    """X[s] = down[src[s]] if src[s] >= 0 else -0.0 (BF16)."""
    X = torch.full((src.numel(), H), NEG0, dtype=down.dtype, device=down.device)
    ok = src >= 0
    X[ok] = down[src[ok]]
    return X


def merge(down, rsrc, Xs):
    """My reference down rows: keep / returned row / +0."""
    out = torch.zeros_like(down)
    keep = rsrc == -1
    out[keep] = down[keep]
    ret = rsrc >= 0
    out[ret] = Xs[rsrc[ret]]
    return out


def ordered_reduce(parts):
    """kp_gred semantics: ((p0 + p1) + p2) + p3, BF16 RNE after every add (fp32 add)."""
    acc = parts[0]
    for p in parts[1:]:
        acc = (acc.float() + p.float()).to(parts[0].dtype)
    return acc


def combine(down, T, topk):
    """cand3 release-temps combine: fp32 sum over top-k of the BF16 route rows -> BF16 partial."""
    return down.float().view(T, topk, -1).sum(dim=1).to(torch.bfloat16)


# ---------------- runtime glue (GPU; kp_iq k22 ops) ----------------
_R = {'L0': None, 'hot': None, 'tabs': {}, 'calls': 0, 'checks': 0, 'stats': {}}


def enabled():
    return os.environ.get('DSV4_KP_IQ_DECBAL2') == '1'


def eligible(info):
    from kp_v41_iq import h5_types
    return all(info[w][1] in h5_types() for w in ('w1', 'w3', 'w2'))


def _tables(info, dev):
    L = info['layer']
    t = _R['tabs'].get(L)
    if t is not None:
        return t
    import kp_v41_decbal as D1          # static per-layer tables (owner, ext ids, peer cold bases) are shared with v1
    b = D1.tables(info, dev)
    import kp_v41_iq as Q
    bt = Q._bal_tables(L, dev)
    locown = torch.tensor([bt['g2l'][o].get(g, -1) for g, o in enumerate(bt['owner'])], dtype=torch.int32)
    if (locown < 0).any():
        raise RuntimeError('decbal2: layer %d has experts without an owner-local index' % L)
    E_ext = b['E_ext']
    t = dict(me=b['me'], Nc=b['Nc'], n_local=b['n_local'], E_ext=E_ext, bases=b['bases'], n_glob=b['n_glob'],
             own=b['own'].to(torch.int32).contiguous(), locown=locown.to(dev), ext=b['ext'].to(torch.int32).contiguous(),
             loc=b['loc'].to(torch.int32).contiguous(), emap_peer=b['emap_peer'], row=info['_pool_row'],
             stats=torch.zeros(2, dtype=torch.int32, device=dev))
    _R['tabs'][L] = t
    return t


def build_all(dev):
    """All tables before any graph capture (H2D copies are not capturable). Called from the first eager MoE call."""
    if _R['L0'] is not None:
        return
    import kp_v41_iq as Q
    infos = Q._S.get('cold_infos') or {}
    Ls = sorted(L for L, i in infos.items() if eligible(i) and i.get('lru') is not None and '_pool_row' in i)
    if not Ls:
        raise RuntimeError('decbal2: no eligible layers (needs IQ_LRU with the pooled emap, IQ2 types)')
    for L in Ls:
        _tables(infos[L], dev)
    _R['L0'] = Ls[0]
    _start_stats_thread(dev)
    _log('rank%d tables built for %d layers (first %d), K=%s cost=%s' % (_tables(infos[Ls[0]], dev)['me'], len(Ls), Ls[0],
                                                                       os.environ.get('DSV4_KP_DECBAL2_K', '2'), costs()))


def _tp():
    from vllm.distributed import parallel_state as ps
    return ps.get_tp_group()


def _capturing():
    """True inside any graph capture, including vLLM's breakable-cudagraph eager breaks (torch reports False there)."""
    if torch.cuda.is_current_stream_capturing():
        return True
    try:
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture as B
        return bool(B.is_active())
    except Exception:
        return False


def _ar(x):
    """Ordered exact all-reduce (kp_gred) on the CURRENT stream: no comm-stream hop, so no events are recorded
    (DBV2c/d died at capture_begin with 'operation not permitted on an event last recorded in a capturing stream')."""
    import kp_v41_reduce as KR
    ex = KR.get_exchange(_tp(), int(os.environ.get('DSV4_KP_V41_GRED_SLOT_MIB', '24')) << 20)
    return ex.reduce(x.contiguous().view(-1, x.shape[-1])).view(x.shape)


def _gather_hot(t):
    """Every rank's live VRAM residency (emap >= 0) for all pooled layers, identical on all ranks (exact: 0/1 values)."""
    import kp_v41_iq as Q
    pool = Q._S['emap_pool']
    hb = torch.zeros((4,) + tuple(pool.shape), dtype=torch.float32, device=pool.device)
    hb[t['me']] = (pool >= 0).float()
    _R['hot'] = _ar(hb).contiguous()


def plan(info, topk_ids, emap):
    try:
        return _plan(info, topk_ids, emap)
    except Exception:
        import traceback; _log('plan FAILED layer %s capturing=%s\n%s' % (info.get('layer'), torch.cuda.is_current_stream_capturing(), traceback.format_exc())); raise


def _plan(info, topk_ids, emap):
    """-> dict for _iq_forward: em_ext (expert_map), emap_ext, E_ext, bases, Nc, rsrc, src, K, T."""
    from kp_v41_iq import _lib
    ops = _lib()
    dev = topk_ids.device
    if _R['L0'] is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('decbal2: tables must be built before graph capture')
        build_all(dev)
    t = _tables(info, dev)
    if info['layer'] == _R['L0'] or _R['hot'] is None:
        _gather_hot(t)
    T, topk = topk_ids.shape
    K = int(os.environ.get('DSV4_KP_DECBAL2_K', '2'))
    ch, cc, cr = costs()
    em_ext = torch.empty(t['n_glob'], dtype=torch.int32, device=dev)
    emap_ext = torch.empty(t['E_ext'], dtype=torch.int32, device=dev)
    emap_ext[t['n_local']:].copy_(t['emap_peer'])
    rsrc = torch.empty(T * topk, dtype=torch.int32, device=dev)
    src = torch.empty(max(K * T, 1), dtype=torch.int32, device=dev)
    ops.decbal_plan(topk_ids.contiguous(), t['own'], t['locown'], _R['hot'], t['row'], t['ext'], t['loc'], emap.contiguous(),
                    t['me'], t['Nc'], K, ch, cc, cr, T, topk, em_ext, emap_ext[:t['n_local']], rsrc, src, t['stats'])
    _R['calls'] += 1
    if _R['calls'] in (1, 400, 40000) and not _capturing():
        s = t['stats'].tolist()
        _log('rank%d call %d layer %d: moves %d over %d plans' % (t['me'], _R['calls'], info['layer'], s[0], s[1]))
    return dict(em_ext=em_ext, emap_ext=emap_ext, E_ext=t['E_ext'], bases=t['bases'], Nc=t['Nc'], rsrc=rsrc, src=src, K=K, T=T)


def exchange(down, db):
    try:
        return _exchange(down, db)
    except Exception:
        import traceback; _log('exchange FAILED capturing=%s\n%s' % (torch.cuda.is_current_stream_capturing(), traceback.format_exc())); raise


def _exchange(down, db):
    """down [nR, H] BF16 route rows as this rank computed them -> in place: this rank's REFERENCE route rows."""
    from kp_v41_iq import _lib
    ops = _lib()
    K, T = db['K'], db['T']
    if K == 0:
        ops.decbal_merge(down, db['rsrc'], down[:0])
        return
    X = torch.empty(K * T, down.shape[1], dtype=down.dtype, device=down.device)
    ops.decbal_pack(down, db['src'], X)
    Xs = _ar(X).contiguous()
    ops.decbal_merge(down, db['rsrc'], Xs)


def stats():
    return {L: t['stats'].tolist() for L, t in _R['tabs'].items()}


def _start_stats_thread(dev):
    """Lab (12-10, DSV4_KP_DECBAL2_STATS_S=N): every N s copy all layers' [moves, plans] counters to the host on a side
    stream and log the totals. Graph replays never return to python, so the call-400 log only sees warm-up. Read-only:
    no main-stream sync, no effect on results (counters may be mid-update; logging only)."""
    per = float(os.environ.get('DSV4_KP_DECBAL2_STATS_S', '0') or 0)
    if per <= 0 or _R.get('stats_thread'):
        return
    import threading, time

    def loop():
        st = torch.cuda.Stream(device=dev)
        while True:
            time.sleep(per)
            try:
                with torch.cuda.stream(st):
                    tabs = list(_R['tabs'].items())
                    host = torch.stack([t['stats'] for _, t in tabs]).to('cpu', non_blocking=True)
                st.synchronize()
                h = host.long()
                mv, pl = int(h[:, 0].sum()), int(h[:, 1].sum())
                top = sorted(((int(h[i, 0]), L) for i, (L, _) in enumerate(tabs)), reverse=True)[:4]
                _log('rank%d stats: moves %d over %d plans (%.3f/plan); top layers %s' % (tabs[0][1]['me'], mv, pl, mv / max(pl, 1), top))
            except Exception as e:
                _log('stats thread error: %r' % (e,))
    _R['stats_thread'] = threading.Thread(target=loop, daemon=True, name='decbal2-stats')
    _R['stats_thread'].start()
