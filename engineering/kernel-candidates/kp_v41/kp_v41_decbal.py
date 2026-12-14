"""Decode expert balancing (DSV4_KP_IQ_DECBAL=1; needs kp_iq k21 moe_gemv_h5b, IQ_BAL tables / epool peer pools).

Per MoE layer per decode call (<= 256 routes), identical on all ranks, GPU-only (graph-capturable, no host sync):
  load[r] = sum over distinct routed experts owned by r of (1 if VRAM-hot else RAT)    (static hot/cold from the manifests)
  K greedy moves: a cold (host-pool) expert of the most loaded rank is taken by the least loaded rank while
  load[a] - load[b] > RAT. Moved experts are read by the new rank from the OWNER's host pool (all ranks map all pools).
Each rank then computes exactly the routes of the experts assigned to it, in an extended local id space
  [0, n_local)              own experts (emap from the live LFU cache, cold slots rebased to rank 'me')
  n_local + q*Nc + j        rank p's cold slot j (q = index of p among the peers)
and the runner's all-reduce still sums the full MoE. Env: DSV4_KP_DECBAL_K (moves, 2), DSV4_KP_DECBAL_RAT (37).
"""
import os, sys
import torch

_T = {}
_ST = {'calls': 0}


def _log(m):
    sys.stderr.write('[kp-v41-decbal] %s\n' % m); sys.stderr.flush()


def tables(info, dev):
    L = info['layer']
    t = _T.get(L)
    if t is not None:
        return t
    import kp_v41_iq as Q, kp_v41_epool
    bt = Q._bal_tables(L, dev)
    me = Q._rank()
    n_glob = bt['n_glob']
    n_local = len(bt['g2l'][me])
    ncs = {len(bt['hostpos'][p]) for p in range(4)}
    if len(ncs) != 1:
        raise RuntimeError('decbal: cold stack sizes differ across ranks for layer %d: %s' % (L, ncs))
    Nc = ncs.pop()
    peers = [p for p in range(4) if p != me]
    own = torch.tensor(bt['owner'], dtype=torch.int64)
    cold = torch.zeros(n_glob, dtype=torch.bool)
    ext = torch.full((n_glob,), -1, dtype=torch.int64)       # global -> extended id if this rank computes it as a borrower
    for q, p in enumerate(peers):
        for g, j in bt['hostpos'][p].items():
            ext[g] = n_local + q * Nc + j
    for p in range(4):
        st = set(kp_v41_epool.manifest(p)['layers'][str(L)]['static_glob'])
        for g in bt['hostpos'][p]:
            if g not in st:
                cold[g] = True
    loc = torch.tensor(bt['g2l_np'][me], dtype=torch.int64)    # global -> own local id (-1 if not mine)
    emap_peer = torch.empty(len(peers) * Nc, dtype=torch.int32)
    for q, p in enumerate(peers):
        emap_peer[q * Nc:(q + 1) * Nc] = -1 - (p * Nc + torch.arange(Nc, dtype=torch.int32))
    bases = {}
    for w in ('w1', 'w3', 'w2'):
        ptrs = []
        for p in range(4):
            v = info[w][3] if p == me else kp_v41_epool.peer_cold(p, L, w)
            if v.shape[0] != Nc:
                raise RuntimeError('decbal: rank %d layer %d %s cold stack %d != %d' % (p, L, w, v.shape[0], Nc))
            ptrs.append(v.data_ptr())
        bases[w] = torch.tensor(ptrs, dtype=torch.int64, device=dev)
    t = dict(me=me, Nc=Nc, n_local=n_local, E_ext=n_local + len(peers) * Nc, own=own.to(dev), cold=cold.to(dev),
             ext=ext.to(dev), loc=loc.to(dev), emap_peer=emap_peer.to(dev), bases=bases, n_glob=n_glob,
             ar=torch.arange(n_glob, device=dev), rk=torch.arange(4, device=dev))
    _T[L] = t
    if L in (0, 39):
        _log('rank%d layer %d tables: n_local %d, Nc %d, E_ext %d, cold experts %d' % (me, L, n_local, Nc, t['E_ext'], int(cold.sum())))
    return t


def build_all(dev):
    """Build every layer's tables (H2D copies are not capturable): called from the first eager MoE call (profile run)."""
    if _T.get('_all'):
        return
    import kp_v41_iq as Q
    for L2, info2 in sorted((Q._S.get('cold_infos') or {}).items()):
        if all(info2[w][1] in (16, 17, 22) for w in ('w1', 'w3', 'w2')):
            tables(info2, dev)
    _T['_all'] = True
    _log('tables built for %d layers' % (len(_T) - 1))


def plan(info, topk_ids, emap):
    """-> (expert_map_ext int32[n_glob], emap_ext int32[E_ext], E_ext, bases). All tensor ops on the GPU."""
    if not _T.get('_all'):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('decbal: tables must be built before graph capture (first eager MoE call)')
        build_all(topk_ids.device)
    t = tables(info, topk_ids.device)
    K = int(os.environ.get('DSV4_KP_DECBAL_K', '2')); RAT = float(os.environ.get('DSV4_KP_DECBAL_RAT', '37'))
    ids = topk_ids.reshape(-1).long()
    valid = ids >= 0
    present = torch.zeros(t['n_glob'], dtype=torch.float32, device=ids.device)
    present.scatter_reduce_(0, torch.where(valid, ids, torch.zeros_like(ids)), valid.float(), 'amax')
    cost = present * torch.where(t['cold'], RAT, 1.0)
    owner = t['own'].clone()
    load = torch.zeros(4, dtype=torch.float32, device=ids.device).index_add_(0, owner, cost)
    movable = present * t['cold'].float()
    for _ in range(K):
        a = torch.argmax(load); b = torch.argmin(load)
        cand = movable * (owner == a).float()
        pick = torch.argmax(cand * (t['ar'] + 1).float())                 # highest-id movable expert of the busiest rank
        ok = (cand.max() > 0) & (load.max() - load.min() > RAT)      # no tensor-index reads (not capturable)
        okf = ok.float()
        owner = torch.where((t['ar'] == pick) & ok, b, owner)
        movable = torch.where(t['ar'] == pick, movable * (1 - okf), movable)
        load = load + okf * RAT * ((t['rk'] == b).float() - (t['rk'] == a).float())
    me = t['me']
    mine_orig = t['own'] == me
    keep = mine_orig & (owner == me)
    borrow = (~mine_orig) & (owner == me)
    em_ext = torch.where(keep, t['loc'], torch.where(borrow, t['ext'], torch.full_like(t['loc'], -1))).to(torch.int32)
    own_em = torch.where(emap >= 0, emap, -1 - (me * t['Nc'] + (-1 - emap)))     # live LFU emap, cold slots rebased to rank me
    emap_ext = torch.cat((own_em.to(torch.int32), t['emap_peer']))
    _ST['calls'] += 1
    if _ST['calls'] in (1, 40, 4000) and not torch.cuda.is_current_stream_capturing():
        _log('rank%d call %d layer %d: borrowed %d, given away %d, load %s' % (
            me, _ST['calls'], info['layer'], int((borrow & (present > 0)).sum()), int((mine_orig & (owner != me) & (present > 0)).sum()),
            [round(float(x), 1) for x in load]))
    return em_ext, emap_ext, t['E_ext'], t['bases'], t['Nc']
