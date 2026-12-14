"""ShardQ live per-chunk sharded indexer compute (stage 3 wiring).

Encapsulates the sharded path so the edit into sparse_attn_indexer.py's chunk loop is tiny and the
flag-off path stays byte-identical to upstream. For one prefill chunk, instead of every TP rank redundantly
computing top-k for ALL rows [token_start:token_end], each rank:
  1. picks its owned rows round-robin by global position (chunk_rr_plan; padded to P=ceil(chunk_len/tp)),
  2. index-selects q/q_scale/weights/ks/ke to those rows,
  3. runs the SAME two kernels (logits, top_k_per_row_prefill) on the owned rows,
  4. all-gathers the [P,512] owned top-k across the TP group (integer all_gather, exact, P2P-off path),
  5. scatters the gathered rows back into the full chunk buffer (scatter_topk_rr).
Bitwise-identical to the redundant path because each row's top-k depends only on that row's own q + the
replicated full KV (independent per row). Prefill chunks only; decode and PCP/DCP (dcp_world_size>1) fall
back to the original path (guarded by the caller).

compute_logits(q_cast, q_scale, weights_rows, ks, ke) -> logits[P, K]
topk_fn(logits, ks, ke, out_topk[P, topk], num_rows) -> writes out_topk
These are passed in from the op so this module needs no vLLM imports (keeps it unit-testable).
"""
import os
import torch
import kp_shardq_meta


def enabled():
    return os.environ.get('DSV4_KP_SHARDQ') == '1'


def _all_gather(t, group, world):
    """Exact integer all-gather of t[P,K] -> [world*P,K]. Uses dist if a real group, else identity (tp=1)."""
    if world == 1 or group is None:
        return t
    import torch.distributed as dist
    out = torch.empty((world * t.shape[0], t.shape[1]), dtype=t.dtype, device=t.device)
    dist.all_gather_into_tensor(out, t.contiguous(), group=group)
    return out


_XCHECK = {'left': int(os.environ.get('DSV4_KP_SHARDQ_XCHECK', '0'))}
_A2A = {}


def _a2a_gather(t, group, world):
    """Exact all-gather of t[P,K] -> [world*P,K] through kp_a2a (host-shm, RCCL-free). all_to_all gives
    out-chunk j = peer j's in-chunk `rank`; feeding `world` copies of t makes that peer j's t."""
    if 'comm' not in _A2A:
        try:
            import kp_a2a_comm  # frozen copy next to this module (prod)
        except ImportError:
            import sys
            d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'kp_a2a')
            if d not in sys.path:
                sys.path.insert(0, d)
            import kp_a2a_comm
        _A2A['comm'] = kp_a2a_comm.KpA2A.get(group)
    comm = _A2A['comm']
    x = t.contiguous().repeat(world, 1)
    assert (x.shape[0] // world) * x.shape[1] * x.element_size() % 16 == 0
    out = comm.all_to_all(x)
    # err is sticky (set once on a spin timeout, never cleared). Reading it syncs the stream, so poll it
    # every _ERR_EVERY calls; a timeout still kills the worker within that many chunks.
    _A2A['n'] = _A2A.get('n', 0) + 1
    if _A2A['n'] % _ERR_EVERY == 0 and int(comm.err.item()) != 0:
        raise RuntimeError('kp_a2a all_to_all reported err=%d' % int(comm.err.item()))
    return out


_FAST = os.environ.get('DSV4_KP_SHARDQ_FAST', '1') == '1'
_ERR_EVERY = max(1, int(os.environ.get('DSV4_KP_SHARDQ_ERRCHECK_EVERY', '16')))
_PLANS = {}


def _fast_plan(chunk_len, phase, world, rank, device):
    """Cached (owned[P], perm[chunk_len], P) on `device`. owner(local i) = (phase + i) % world, identical to
    chunk_rr_plan. perm maps local row i -> its row in the rank-ordered gathered [world*P, K] buffer."""
    key = (chunk_len, phase, world, rank, str(device))
    hit = _PLANS.get(key)
    if hit is None:
        plan = kp_shardq_meta.chunk_rr_plan(chunk_len, phase, world)
        P = plan['P']
        perm = torch.empty(chunk_len, dtype=torch.long)
        for r in range(world):
            v = plan['valid'][r]
            perm[plan['dest'][r][v]] = r * P + torch.arange(P)[v]
        hit = (plan['owned'][rank].to(device), perm.to(device), P)
        if len(_PLANS) > 4096:
            _PLANS.clear()
        _PLANS[key] = hit
    return hit


_SELFCHECK = {'left': int(os.environ.get('DSV4_KP_SHARDQ_SELFCHECK', '0')), 'done': 0, 'bad': 0}


def _selfcheck_log(msg):
    d = os.environ.get('DSV4_KP_SHARDQ_DIR', '/tmp')
    try:
        open(os.path.join(d, 'shardq-selfcheck.txt'), 'a').write(msg + '\n')
    except Exception:
        pass


def sharded_chunk_topk(q_slice_cast, q_scale_slice, weights_rows, ks, ke,
                       topk_indices, topk_tokens, token_start,
                       rank, world, group, compute_logits, topk_fn):
    """Fill topk_indices[chunk_len, topk_tokens] via the sharded path. chunk_len = topk_indices.shape[0]."""
    chunk_len = topk_indices.shape[0]
    if (_FAST and world > 1 and _SELFCHECK['left'] <= 0 and _XCHECK['left'] <= 0
            and os.environ.get('DSV4_KP_SHARDQ_GATHER', 'a2a') == 'a2a'):
        # FAST PATH: cached device-side plan, one gather, one permutation. Same rows, same kernels,
        # same transport as the checked path below; only the Python bookkeeping is removed.
        owned, perm, P = _fast_plan(chunk_len, token_start % world, world, rank, topk_indices.device)
        ks_o = ks.index_select(0, owned); ke_o = ke.index_select(0, owned)
        logits_o = compute_logits(
            q_slice_cast.index_select(0, owned),
            q_scale_slice.index_select(0, owned) if q_scale_slice is not None else None,
            weights_rows.index_select(0, owned), ks_o, ke_o)
        topk_o = torch.empty((P, topk_tokens), dtype=topk_indices.dtype, device=topk_indices.device)
        topk_fn(logits_o, ks_o, ke_o, topk_o, P)
        gathered = _a2a_gather(topk_o, group, world)
        topk_indices.copy_(gathered.index_select(0, perm))
        return
    plan = kp_shardq_meta.chunk_rr_plan(chunk_len, token_start, world)
    P = plan['P']
    owned = plan['owned'][rank].to(topk_indices.device)
    q_o = q_slice_cast.index_select(0, owned)
    qs_o = q_scale_slice.index_select(0, owned) if q_scale_slice is not None else None
    w_o = weights_rows.index_select(0, owned)
    ks_o = ks.index_select(0, owned)
    ke_o = ke.index_select(0, owned)
    logits_o = compute_logits(q_o, qs_o, w_o, ks_o, ke_o)
    topk_o = torch.empty((P, topk_tokens), dtype=topk_indices.dtype, device=topk_indices.device)
    topk_fn(logits_o, ks_o, ke_o, topk_o, P)
    _mode = os.environ.get('DSV4_KP_SHARDQ_GATHER', 'a2a')
    if _mode == 'a2a' and world > 1:
        gathered = _a2a_gather(topk_o, group, world)  # exact host-shm transport (kp_a2a)
    else:
        gathered = _all_gather(topk_o, group, world)  # [world*P, topk]
    # TRANSPORT CROSS-CHECK (runs on ALL ranks so the collectives stay matched): compare the kp_a2a
    # gather against the stock dist.all_gather_into_tensor (RCCL), and each against this rank's own slot.
    if _XCHECK['left'] > 0 and world > 1:
        _XCHECK['left'] -= 1
        try:
            g_a2a = gathered if _mode == 'a2a' else _a2a_gather(topk_o, group, world)
            g_dist = _all_gather(topk_o, group, world) if _mode == 'a2a' else gathered
            own = slice(rank * P, (rank + 1) * P)
            a_own = int((g_a2a[own] == topk_o).all(dim=1).sum().item())
            d_own = int((g_dist[own] == topk_o).all(dim=1).sum().item())
            rows_eq = (g_a2a == g_dist).all(dim=1)
            per_slot = [int(rows_eq[r * P:(r + 1) * P].sum().item()) for r in range(world)]
            bad = (~rows_eq).nonzero().flatten()[:12].tolist()
            _selfcheck_log('XCHECK rank=%d ts=%d P=%d dtype=%s a2a_own_ok=%d/%d dist_own_ok=%d/%d '
                           'a2a_eq_dist_rows_per_slot=%s first_bad_rows=%s'
                           % (rank, token_start, P, str(topk_o.dtype), a_own, P, d_own, P, per_slot, bad))
        except Exception as e:
            _selfcheck_log('XCHECK rank=%d ERROR %r' % (rank, e))
    per_rank = [gathered[r * P:(r + 1) * P] for r in range(world)]
    full = kp_shardq_meta.scatter_topk_rr(per_rank, plan, chunk_len, topk_tokens,
                                          device=topk_indices.device, pad_value=-1)
    # In-serve exactness self-check: compute the FULL unsharded reference for this chunk with the SAME
    # kernels (all rows) and assert the sharded+scattered result is byte-identical. First N chunks only.
    if _SELFCHECK['left'] > 0 and rank == 0:
        ref = torch.empty_like(full)
        logits_full = compute_logits(q_slice_cast, q_scale_slice, weights_rows, ks, ke)
        topk_fn(logits_full, ks, ke, ref, chunk_len)
        exact = bool(torch.equal(full, ref))
        # DETERMINISM PROBE: recompute the FULL (unsharded) path a 2nd time, compare to ref. If ref != ref2,
        # the indexer pipeline is NON-deterministic run-to-run -> bit-exact ShardQ is impossible by definition
        # (can't match a non-reproducible reference). No sharding involved in this comparison.
        try:
            ref2 = torch.empty_like(full)
            logits_full2 = compute_logits(q_slice_cast, q_scale_slice, weights_rows, ks, ke)
            topk_fn(logits_full2, ks, ke, ref2, chunk_len)
            r2s, _ = ref2.sort(dim=1); rsref, _ = ref.sort(dim=1)
            _det_set = int((r2s == rsref).all(dim=1).sum().item())
            _det_logit = float((logits_full2.float() - logits_full.float())[
                torch.isfinite(logits_full2) & torch.isfinite(logits_full)].abs().max().item())
        except Exception:
            _det_set = -1; _det_logit = -1.0
        # SET match (sorted, ignoring order): attention over the selected keys is order-invariant, so a
        # set match == model-exact even if index ORDER differs (top-k tie ordering). This is the real bar.
        fs, _ = full.sort(dim=1)
        rs, _ = ref.sort(dim=1)
        set_ok_rows = int((fs == rs).all(dim=1).sum().item())
        exact_rows = int((full == ref).all(dim=1).sum().item())
        set_exact = (set_ok_rows == chunk_len)
        # LOGITS batch-dependence probe: are the owned-row logits identical to the full-batch logits for
        # the same physical rows? If ~0, the logits kernel is batch-invariant and only top-k selection
        # diverges (maybe fixable); if large, the logits kernel itself is batch-shape-dependent (blocker).
        try:
            _o = plan['owned'][rank].to(full.device)
            _v = plan['valid'][rank].to(full.device)
            _qo = q_slice_cast.index_select(0, _o)
            _qso = q_scale_slice.index_select(0, _o) if q_scale_slice is not None else None
            _lo = compute_logits(_qo, _qso, weights_rows.index_select(0, _o),
                                 ks.index_select(0, _o), ke.index_select(0, _o))
            _lf = logits_full.index_select(0, _o)
            _lo = _lo[_v].float(); _lf = _lf[_v].float()
            _fin = torch.isfinite(_lo) & torch.isfinite(_lf)  # ignore masked -inf columns
            _ldiff = float((_lo[_fin] - _lf[_fin]).abs().max().item()) if bool(_fin.any()) else 0.0
            # correlation: how many owned+valid rows do REAL top-k (candidates > topk)?
            _cand = (ke - ks)
            _co = _cand.index_select(0, _o)[_v]
            _big = int((_co > topk_tokens).sum().item()); _nrows = int(_co.numel())
            # OWNER split: do rows owned by THIS rank (rank 0, same K as the ref) set-match more than
            # rows owned by OTHER ranks? If rank0-owned ~100% but others < 100% -> cross-rank K/logit
            # difference is the cause (ShardQ architecturally non-exact).
            _rok = (fs == rs).all(dim=1)
            _m0mask = torch.zeros(chunk_len, dtype=torch.bool, device=full.device)
            _m0mask[_o[_v]] = True
            _o0m = int(_rok[_m0mask].sum().item()); _o0n = int(_m0mask.sum().item())
            _o1m = int(_rok[~_m0mask].sum().item()); _o1n = int((~_m0mask).sum().item())
            # ISOLATION: topk_o = rank0's DIRECT canonical for owned rows (BEFORE gather/scatter).
            # (a) direct vs post-scatter full[owned] -> gather/scatter integrity.
            # (b) direct vs ref[owned]            -> canonical-on-subset vs canonical-on-full (invariance in-serve).
            _do = topk_o[_v]
            _fo = full.index_select(0, _o[_v])
            _ro2 = ref.index_select(0, _o[_v])
            _ds, _ = _do.sort(dim=1); _fss, _ = _fo.sort(dim=1); _rss, _ = _ro2.sort(dim=1)
            _gs_match = int((_ds == _fss).all(dim=1).sum().item())      # direct vs scatter
            _cs_match = int((_ds == _rss).all(dim=1).sum().item())      # direct vs ref
            _iso_n = int(_v.sum().item())
        except Exception as _e:
            _ldiff = -1.0; _big = -1; _nrows = -1; _o0m = _o0n = _o1m = _o1n = -1
            _gs_match = _cs_match = _iso_n = -1
        # FAST-PATH equivalence on the live tensors: cached owned rows + single permutation == checked result.
        try:
            _fo_, _fp_, _fP_ = _fast_plan(chunk_len, token_start % world, world, rank, topk_indices.device)
            _fast_ok = bool(_fP_ == P and torch.equal(_fo_, owned)
                            and torch.equal(gathered.index_select(0, _fp_), full))
        except Exception:
            _fast_ok = False
        _selfcheck_log('FASTEQ ts=%d len=%d ok=%s nreq_ks=%d' % (token_start, chunk_len, _fast_ok,
                                                               int(torch.unique(ks).numel())))
        _SELFCHECK['left'] -= 1; _SELFCHECK['done'] += 1
        if not set_exact:
            _SELFCHECK['bad'] += 1
            # how far off are the set mismatches? count differing elements per mismatching row
            diff = int((fs != rs).sum().item())
            _selfcheck_log('chunk ts=%d len=%d EXACT=%s set_match_rows=%d/%d exact_rows=%d set_diff_elems=%d logits_maxabsdiff=%.6g realtopk_rows=%d/%d rank0own_match=%d/%d otherown_match=%d/%d FULL_DETERMINISM_set=%d/%d full_logit_rerun_diff=%.6g ISO_direct_vs_scatter=%d/%d ISO_direct_vs_ref=%d/%d'
                           % (token_start, chunk_len, exact, set_ok_rows, chunk_len, exact_rows, diff, _ldiff, _big, _nrows, _o0m, _o0n, _o1m, _o1n, _det_set, chunk_len, _det_logit, _gs_match, _iso_n, _cs_match, _iso_n))
        else:
            _selfcheck_log('chunk ts=%d len=%d SET_EXACT=True (byte_exact=%s exact_rows=%d/%d logits_maxabsdiff=%.6g) done=%d bad=%d'
                           % (token_start, chunk_len, exact, exact_rows, chunk_len, _ldiff, _SELFCHECK['done'], _SELFCHECK['bad']))
    topk_indices.copy_(full)


# ---------------------------------------------------------------------------
def _test():
    # Mock the two kernels: row-independent top-k = fn(ks[row], ke[row], q row sum). Verify the sharded
    # orchestration (slice -> simulated all-gather -> scatter) reproduces the unsharded reference exactly,
    # with a simulated 'world' by running every rank in-process and concatenating (identity all_gather path
    # is replaced by manual stitching to emulate the collective).
    torch.manual_seed(1)
    topk_tokens = 8

    def compute_logits(q, qs, w, ks, ke):
        # deterministic per-row 'logits' encoding the row identity via ks/ke/q
        base = (ks.to(torch.float64) * 1e6 + ke.to(torch.float64) * 1e3 + q.sum(dim=1).to(torch.float64))
        return base.view(-1, 1).repeat(1, 4)

    def topk_fn(logits, ks, ke, out, num_rows):
        # per-row top-k = arange + round(logits[:,0]); row-independent
        v = logits[:, 0].round().to(torch.int64)
        out.copy_(torch.arange(out.shape[1]).view(1, -1) + v.view(-1, 1))

    for world in (1, 2, 4):
        for chunk_len in (1, 5, 512, 1024, 1000):
            for token_start in (0, 2, 7):
                D = 16
                q_full = torch.randn(chunk_len, D)
                w_full = torch.randn(chunk_len, 4)
                ks = torch.arange(chunk_len) // 7
                ke = ks + torch.arange(chunk_len) // 4 + 1
                # unsharded reference
                ref = torch.empty(chunk_len, topk_tokens, dtype=torch.int64)
                topk_fn(compute_logits(q_full, None, w_full, ks, ke), ks, ke, ref, chunk_len)
                # sharded: emulate the collective by gathering every rank's owned topk in-process
                plan = kp_shardq_meta.chunk_rr_plan(chunk_len, token_start, world)
                P = plan['P']
                per_rank_topk = []
                for r in range(world):
                    owned = plan['owned'][r]
                    lo = compute_logits(q_full.index_select(0, owned), None, w_full.index_select(0, owned),
                                        ks.index_select(0, owned), ke.index_select(0, owned))
                    to = torch.empty(P, topk_tokens, dtype=torch.int64)
                    topk_fn(lo, ks.index_select(0, owned), ke.index_select(0, owned), to, P)
                    per_rank_topk.append(to)
                got = kp_shardq_meta.scatter_topk_rr(per_rank_topk, plan, chunk_len, topk_tokens)
                assert torch.equal(got, ref), (world, chunk_len, token_start)
    print("kp_shardq_live: ALL TESTS PASS (sharded chunk orchestration == unsharded reference, bitwise)")


if __name__ == '__main__':
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    _test()
