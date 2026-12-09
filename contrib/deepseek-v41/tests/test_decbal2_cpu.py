"""CPU tests for kp_v41_decbal2 (reference contract). python3 test_decbal2_cpu.py"""
import glob, json, os, random, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'runtime'))
import kp_v41_decbal2 as D

MAN = os.environ['V41_DECBAL_MANIFESTS']


def owners(L):
    own = torch.full((384,), -1, dtype=torch.int64)
    static = torch.zeros(384, dtype=torch.bool)
    for r in range(4):
        m = json.load(open(glob.glob(MAN + '/*-r%d.json' % r)[0]))['layers'][str(L)]
        own[m['all_glob']] = r
        static[m['static_glob']] = True
    assert (own >= 0).all()
    return own, static


def bits(x):
    return x.contiguous().view(torch.int16)


def rows(nR, H, gen, special):
    v = (torch.randn(nR, H, generator=gen) * torch.exp(torch.randn(nR, 1, generator=gen) * 4)).to(torch.bfloat16)
    if special:
        flat = v.view(-1)
        n = flat.numel()
        idx = torch.randint(0, n, (n // 8,), generator=gen)
        flat[idx[: n // 32]] = -0.0
        flat[idx[n // 32: n // 16]] = 0.0
        flat[idx[n // 16: n // 12]] = torch.tensor(1e-40).to(torch.bfloat16)       # bf16 subnormal
        flat[idx[n // 12:]] = torch.tensor(256.0).to(torch.bfloat16) * torch.sign(torch.randn(len(idx[n // 12:]), generator=gen)).to(torch.bfloat16)
    return v


def one_case(L, T, topk, K, seed, special):
    gen = torch.Generator().manual_seed(seed)
    own, static = owners(L)
    hot = static.clone()
    for r in range(4):                                   # 21 random live LFU-resident experts per rank
        cand = ((own == r) & ~static).nonzero().flatten()
        hot[cand[torch.randperm(cand.numel(), generator=gen)[:21]]] = True
    ids = torch.stack([torch.randperm(384, generator=gen)[:topk] for _ in range(T)]).reshape(-1)
    if seed % 7 == 0:                                    # padded routes
        ids[-topk:] = -1
    cost = D.costs()
    comp, mv, mto = D.plan_ref(ids, own, hot, K, cost)
    nR = ids.numel(); H = 64
    v = rows(nR, H, gen, special)
    # exactly once + moved experts are cold, originally owned elsewhere
    tabs = [D.routes_ref(ids, own, comp, mv, mto, r, T, topk) for r in range(4)]
    cover = torch.stack([t[2] for t in tabs]).sum(0)
    valid = ids >= 0
    assert (cover[valid] == 1).all() and (cover[~valid] == 0).all(), 'exactly-once violated'
    for m, g in enumerate(mv.tolist()):
        if g >= 0:
            assert not hot[g] and int(comp[g]) == int(mto[m]) != int(own[g])
    # loads: max never increases
    def loads(cmap):
        c = torch.zeros(384, dtype=torch.int64); vv = ids[valid].long(); c.index_add_(0, vv, torch.ones_like(vv))
        w = torch.where(hot, cost[0], cost[1]) + cost[2] * c
        return [int(w[(c > 0) & (cmap == r)].sum()) for r in range(4)]
    assert max(loads(comp)) <= max(loads(own))
    # bitwise: reference per-rank route rows vs balanced (computed rows + returned rows)
    ref_down = [torch.where((own[ids.clamp_min(0)] == r) & valid, 1, 0).bool().unsqueeze(1) for r in range(4)]
    ref_down = [torch.where(msk, v, torch.zeros_like(v)) for msk in ref_down]
    my_down = [torch.where(t[2].unsqueeze(1), v, torch.zeros_like(v)) for t in tabs]
    Xs = D.ordered_reduce([D.pack(my_down[r], tabs[r][1], H) for r in range(4)])
    merged = [D.merge(my_down[r], tabs[r][0], Xs) for r in range(4)]
    for r in range(4):
        assert torch.equal(bits(merged[r]), bits(ref_down[r])), 'rank %d route rows differ' % r
    P_ref = [D.combine(ref_down[r], T, topk) for r in range(4)]
    P_bal = [D.combine(merged[r], T, topk) for r in range(4)]
    for r in range(4):
        assert torch.equal(bits(P_ref[r]), bits(P_bal[r]))
    assert torch.equal(bits(D.ordered_reduce(P_ref)), bits(D.ordered_reduce(P_bal)))
    return int((mv >= 0).sum())


def test_neg_zero_identity():
    x = torch.tensor([-0.0, 0.0, 1e-40, -1e-40, 3.0, float('inf')]).to(torch.bfloat16)
    n = torch.full_like(x, -0.0)
    for parts in ([x, n, n, n], [n, x, n, n], [n, n, n, x]):
        assert torch.equal(bits(D.ordered_reduce(parts)), bits(x))
    # +0 is NOT an identity for -0 (why X is filled with -0.0)
    z = torch.zeros_like(x)
    assert not torch.equal(bits(D.ordered_reduce([z, x, z, z])), bits(x))


def test_grouping_counterexample_is_preserved():
    # the 2026-11-29 counterexample: moving an expert into another rank's partial changes BF16 rounding; v2 must not
    a = torch.tensor([256.0]).to(torch.bfloat16); b = torch.tensor([1.0]).to(torch.bfloat16); c = torch.tensor([-256.0]).to(torch.bfloat16)
    naive = ((a.float() + b.float()).to(torch.bfloat16).float() + c.float()).to(torch.bfloat16)
    ref = (a.float() + (b.float() + c.float()).to(torch.bfloat16).float()).to(torch.bfloat16)
    assert not torch.equal(naive, ref)


def test_randomized():
    random.seed(0)
    moved = 0; n = 0
    for seed in range(1200):
        L = seed % 40
        T = [1, 2, 4, 8, 12, 16][seed % 6]
        K = [1, 2, 3, 4][seed % 4]
        moved += one_case(L, T, 6, K, seed, special=(seed % 3 == 0)); n += 1
    assert moved > n // 3, 'planner almost never moves: %d moves in %d cases' % (moved, n)
    print('randomized: %d cases, %d moves' % (n, moved))


def test_plan_is_rank_independent_and_deterministic():
    own, static = owners(5)
    ids = torch.randint(0, 384, (48,))
    a = D.plan_ref(ids, own, static, 4, D.costs()); b = D.plan_ref(ids.clone(), own.clone(), static.clone(), 4, D.costs())
    assert all(torch.equal(x, y) for x, y in zip(a, b))


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_'):
            fn(); print('PASS', name)
