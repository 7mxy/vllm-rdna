"""DECSPLIT (DSV4_KP_IQ_DECSPLIT=1, 2026-12-12): decode cold-expert 4-way row split, bit-exact vs the unsplit reference.

Problem (FT73 rocprof, prod mhc4-wsm2): after the MoE the ordered all-reduce waits 12-17 ms per decode cycle for the rank
with the most COLD (host-resident, PCIe-read) experts. decbal2 moved whole experts and found ~0 useful moves.
DECSPLIT splits every active cold expert (up to S per layer) across the 4 ranks by OUTPUT ROWS:
  A. rank r computes gate/up rows [r*I/4, (r+1)*I/4) of each split expert (moe_gemv_h5b on a one-expert "pool" whose base is
     the owner's host copy + r's row offset -> same weight bytes, same kernel, same per-element dot order), applies the same
     act (moe_act_round == moe_act + 128-block round; 512-column slices keep the 128-blocks), and all ranks exchange the
     BF16 slices with the exact ordered all-reduce (every other rank contributes -0.0, the additive identity);
  B. rank r computes down rows [r*H/4, (r+1)*H/4) over the full I (same order), rounds to BF16 (the reference rounds every
     route row to BF16 before the top-k sum, so rounding commutes with slicing), same -0.0 exchange;
  C. the owner skips the split experts in its own launches (group id -> sentinel) and scatters the exchanged rows into its
     f32 route rows at the owner's group positions (bf16 -> f32 -> bf16 is the identity), so its partial P_r is unchanged.
Every rank runs the plan on identical inputs (topk ids/weights and the per-step gathered residency) -> identical slots.
Env: DSV4_KP_DECSPLIT_S (8) slots/layer, DSV4_KP_DECSPLIT_CHECK (0) eager bitwise self-checks, DSV4_KP_DECSPLIT_LIB,
DSV4_KP_DECSPLIT_STATS_S (0) stats log period.
"""
import os, sys
import torch

_R = {'L0': None, 'hot': None, 'tabs': {}, 'lib': False, 'stats_thread': None, 'emap': {}, 'ar': None}
_DEF_LIB = '/opt/deepseek-v41/kernels/kp_v41/route/build/ds1/kp_route_ds1.so'


def _log(m):
    sys.stderr.write('[kp-v41-decsplit] %s\n' % m); sys.stderr.flush()


def _ops():
    if not _R['lib']:
        torch.ops.load_library(os.environ.get('DSV4_KP_DECSPLIT_LIB', _DEF_LIB))
        _R['lib'] = True
    return torch.ops.kp_dsplit


def slots():
    return int(os.environ.get('DSV4_KP_DECSPLIT_S', '8'))


def eligible(info):
    from kp_v41_iq import h5_types
    if not all(info[w][1] in h5_types() for w in ('w1', 'w3', 'w2')):
        return False
    if info.get('lru') is None or '_pool_row' not in info:
        return False
    return all(info[w][3].size(1) % 128 == 0 and info[w][3].size(1) >= 512 for w in ('w1', 'w3', 'w2'))


def _slice(N, r):
    """Rank r's output-row slice [c0, c0+n) in 128-row blocks (V4.1: I=2304 -> 640/640/512/512, keeps the 128-col act-round blocks)."""
    nb = N // 128
    cnt = [nb // 4 + (1 if q < nb % 4 else 0) for q in range(4)]
    return 128 * sum(cnt[:r]), 128 * cnt[r]


def _tables(info, dev):
    L = info['layer']
    t = _R['tabs'].get(L)
    if t is not None:
        return t
    import kp_v41_decbal as D1, kp_v41_iq as Q
    b = D1.tables(info, dev)
    bt = Q._bal_tables(L, dev)
    me, n_glob = b['me'], b['n_glob']
    own = bt['owner']
    cold = b['cold'].cpu().tolist()
    pool = Q._S['emap_pool']
    nl, nloc = pool.shape
    row = info['_pool_row']
    locown = [bt['g2l'][own[g]].get(g, -1) for g in range(n_glob)]
    hidx = [own[g] * nl * nloc + row * nloc + locown[g] if (cold[g] and 0 <= locown[g] < nloc) else -1 for g in range(n_glob)]
    addr, offr, dims, c0s = [], [], {}, {}
    for w in ('w1', 'w3', 'w2'):
        cs = info[w][3]
        eb, rb, N = cs.stride(0), cs.stride(1), cs.size(1)
        ptr = b['bases'][w].cpu().tolist()
        addr.append([ptr[own[g]] + bt['hostpos'][own[g]][g] * eb if (cold[g] and g in bt['hostpos'][own[g]]) else -1
                     for g in range(n_glob)])
        c0, n = _slice(N, me)
        offr.append(c0 * rb)
        dims[w], c0s[w] = n, c0
        # one-expert dummy "hot" view: only its shape/row bytes are used (emap < 0 -> cold_bases path)
    t = dict(me=me, n_glob=n_glob, row=row, dims=dims, c0=c0s,
             own=torch.tensor(own, dtype=torch.int32, device=dev), locown=torch.tensor(locown, dtype=torch.int32, device=dev),
             hidx=torch.tensor(hidx, dtype=torch.int64, device=dev), addr=torch.tensor(addr, dtype=torch.int64, device=dev).contiguous(),
             offr=torch.tensor(offr, dtype=torch.int64, device=dev),
             dw={w: info[w][0][:1, :dims[w]] for w in ('w1', 'w3', 'w2')},
             stats=torch.zeros(4, dtype=torch.int32, device=dev), n_split=sum(1 for h in hidx if h >= 0))
    for w in ('w1', 'w3', 'w2'):
        if not t['dw'][w].is_contiguous():
            raise RuntimeError('decsplit: layer %d %s hot slice not contiguous' % (L, w))
    _R['tabs'][L] = t
    return t


def build_all(dev):
    """All tables + constants before any graph capture (H2D copies are not capturable)."""
    if _R['L0'] is not None:
        return
    import kp_v41_iq as Q
    _ops()
    infos = Q._S.get('cold_infos') or {}
    Ls = sorted(L for L, i in infos.items() if eligible(i))
    if not Ls:
        raise RuntimeError('decsplit: no eligible layers (needs IQ_LRU pooled emap, h5 types)')
    for L in Ls:
        _tables(infos[L], dev)
    S = slots()
    _R['emap'][S] = (-1 - torch.arange(S, dtype=torch.int32)).to(dev)
    _R['ar'] = torch.arange(S * 64, dtype=torch.int32, device=dev)
    _R['L0'] = Ls[0]
    t0 = _R['tabs'][Ls[0]]
    _log('rank%d tables for %d layers (first %d), S=%d, splittable experts layer %d: %d' % (t0['me'], len(Ls), Ls[0], S, Ls[0], t0['n_split']))
    _start_stats_thread(dev)


def _gather_hot(me):
    """Every rank's live VRAM residency (emap >= 0), all pooled layers, identical on all ranks (exact 0/1 sum)."""
    import kp_v41_iq as Q, kp_v41_decbal2 as D2
    pool = Q._S['emap_pool']
    hb = torch.zeros((4,) + tuple(pool.shape), dtype=torch.float32, device=pool.device)
    hb[me] = (pool >= 0).float()
    _R['hot'] = D2._ar(hb).contiguous()


def plan(info, topk_ids, topk_weights, soff, grp_e, E, nrow):
    """-> dict or None. grp_e_skip replaces the owner's group ids (split experts -> sentinel E)."""
    dev = topk_ids.device
    if _R['L0'] is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('decsplit: tables must be built before graph capture')
        build_all(dev)
    t = _R['tabs'].get(info['layer'])
    if t is None:
        return None
    if info['layer'] == _R['L0'] or _R['hot'] is None:
        _gather_hot(t['me'])
    S = slots()
    T, topk = topk_ids.shape
    if T > 64:
        return None
    wts = topk_weights if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous()) else topk_weights.float().contiguous()
    P = dict(S=S, T=T, t=t,
             bases=torch.empty(3, S, dtype=torch.int64, device=dev),
             ge=torch.empty(S, dtype=torch.int32, device=dev), gb=torch.empty(S, dtype=torch.int32, device=dev),
             gn=torch.empty(S, dtype=torch.int32, device=dev),
             tok=torch.empty(S * T, dtype=torch.int32, device=dev), ws=torch.empty(S * T, dtype=torch.float32, device=dev),
             dst=torch.empty(S * T, dtype=torch.int64, device=dev), grp_e=torch.empty_like(grp_e))
    _ops().plan(topk_ids.contiguous(), wts, _R['hot'].view(-1), t['hidx'], t['own'], t['locown'], t['addr'], t['offr'],
                soff, grp_e.contiguous(), E, t['me'], S, nrow, P['bases'], P['ge'], P['gb'], P['gn'], P['tok'], P['ws'],
                P['dst'], P['grp_e'], t['stats'])
    return P


def _act(ga, ua, ws, limit):
    import kp_v41_iq as Q
    from vllm.model_executor.layers.fused_moe.experts import rdna2_mxfp4_moe as RM
    ops = Q._lib()
    lim_f, has_l = (float(limit), 1) if limit is not None else (0.0, 0)
    if (os.environ.get('DSV4_KP_IQ_ACT_ROUND') == '1' and os.environ.get('DSV4_KP_IQ_FUSED_QDQ') == '1'
            and hasattr(ops, 'moe_act_round') and not Q._S.get('act_round_off')):
        return ops.moe_act_round(ga, ua, ws, lim_f, has_l)
    return Q._iq_bf16_qdq(RM, ops.moe_act(ga, ua, ws, lim_f, has_l))


def phase_a(xq, info, P, limit):
    """Split experts' gate/up slices + act on this rank -> exchanged BF16 dq rows [S*T, I] (all ranks)."""
    import kp_v41_iq as Q, kp_v41_decbal2 as D2
    ops = Q._lib()
    t, S, T = P['t'], P['S'], P['T']
    R = S * T
    w1, t1, K = info['w1'][:3]; w3, t3, _ = info['w3'][:3]
    n = t['dims']['w1']
    I = info['w1'][3].size(1)
    emap = _R['emap'][S]
    ga = torch.empty(R, n, dtype=torch.float32, device=xq.device)
    ua = torch.empty(R, n, dtype=torch.float32, device=xq.device)
    ops.moe_gemv_h5b(xq, t['dw']['w1'], P['bases'][0], 1, emap, t1, K, P['ge'], P['gb'], P['gn'], P['tok'], ga, 2, 8)
    ops.moe_gemv_h5b(xq, t['dw']['w3'], P['bases'][1], 1, emap, t3, K, P['ge'], P['gb'], P['gn'], P['tok'], ua, 2, 8)
    dqs = _act(ga, ua, P['ws'], limit)
    del ga, ua
    B = torch.empty(R, I, dtype=torch.bfloat16, device=xq.device)
    _ops().place(dqs, B, t['c0']['w1'])
    return D2._ar(B).contiguous()


def phase_b(dqf, info, P, ds):
    """Split experts' down slices -> exchanged BF16 route rows; the owner scatters them into ds (its f32 route rows)."""
    import kp_v41_iq as Q, kp_v41_decbal2 as D2
    ops = Q._lib()
    t, S, T = P['t'], P['S'], P['T']
    R = S * T
    w2, t2, I = info['w2'][:3]
    n = t['dims']['w2']
    H = info['w2'][3].size(1)
    y = torch.empty(R, n, dtype=torch.float32, device=dqf.device)
    ops.moe_gemv_h5b(dqf, t['dw']['w2'], P['bases'][2], 1, _R['emap'][S], t2, I, P['ge'], P['gb'], P['gn'], _R['ar'][:R], y, 2, 8)
    D = torch.empty(R, H, dtype=torch.bfloat16, device=dqf.device)
    _ops().place(y, D, t['c0']['w2'])
    del y
    D = D2._ar(D).contiguous()
    _ops().scatter(D, P['dst'], ds)


def stats():
    return {L: t['stats'].tolist() for L, t in _R['tabs'].items()}


def _start_stats_thread(dev):
    per = float(os.environ.get('DSV4_KP_DECSPLIT_STATS_S', '0') or 0)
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
                sp, ov, pl = int(h[:, 0].sum()), int(h[:, 1].sum()), int(h[:, 2].sum())
                _log('rank%d stats: split %d overflow %d over %d plans (%.3f split/plan, %.3f overflow/plan)' % (
                    tabs[0][1]['me'], sp, ov, pl, sp / max(pl, 1), ov / max(pl, 1)))
            except Exception as e:
                _log('stats thread error: %r' % (e,))
    _R['stats_thread'] = threading.Thread(target=loop, daemon=True, name='decsplit-stats')
    _R['stats_thread'].start()
