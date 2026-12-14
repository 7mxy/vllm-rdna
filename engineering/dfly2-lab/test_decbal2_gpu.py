"""Single-GPU check of kp_iq k22 decbal_plan / decbal_pack / decbal_merge against the CPU reference contract.
usage: test_decbal2_gpu.py OUT.json   (window_tune PREBOOT_KERNEL_DRIVER)"""
import json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kp_v41_decbal2 as D
import test_decbal2_cpu as C
LIB = os.environ.get('DECBAL2_LIB', '/opt/deepseek-v41/kernels/kp_v41/iq2port/kern/build/k22/kp_iq_k22.so')
if os.environ.get('DECBAL2_MOCK') == '1':          # CPU dry run of the harness itself (ops = reference implementations)
    class _M:
        @staticmethod
        def decbal_plan(ids, own, locown, hb, row, ext, loc, emap, me, Nc, K, ch, cc, cr, T, topk, em_ext, emo, rsrc, src, st):
            hot = torch.tensor([bool(hb[int(own[e]), row, int(locown[e])] > 0.5) for e in range(own.numel())])
            comp, mv, mto = D.plan_ref(ids, own, hot, K, (ch, cc, cr)) if K else (own.long().clone(), torch.tensor([], dtype=torch.int64), torch.tensor([], dtype=torch.int64))
            r, s_, _ = D.routes_ref(ids, own.long(), comp, mv, mto, me, T, topk)
            em_ext.copy_(torch.where(comp == me, torch.where(own.long() == me, loc.long(), ext.long()), torch.full_like(comp, -1)))
            emo.copy_(torch.where(emap >= 0, emap, -1 - (me * Nc + (-1 - emap)))); rsrc.copy_(r); src[:K * T].copy_(s_); st[0] += int((mv >= 0).sum())
        @staticmethod
        def decbal_pack(down, src, X):
            X.copy_(D.pack(down, src[:X.shape[0]].long(), X.shape[1]))
        @staticmethod
        def decbal_merge(down, rsrc, Xs):
            r = rsrc.long()
            down.copy_(torch.where((r == -1).unsqueeze(1), down, torch.where((r >= 0).unsqueeze(1), Xs[r.clamp_min(0)] if Xs.numel() else torch.zeros_like(down), torch.zeros_like(down))))
    ops = _M(); dev = torch.device('cpu')
    torch.cuda.synchronize = lambda: None
else:
    torch.ops.load_library(LIB)
    ops = torch.ops.kp_iq
    dev = torch.device('cuda')
out = {'lib': LIB, 'cases': 0, 'moves': 0, 'fail': []}
cost = D.costs()
NL, nloc = 40, 96
t0 = time.time()
for seed in range(1500):
    L = seed % 40; T = [1, 2, 4, 8, 12, 16][seed % 6]; topk = 6; K = [0, 1, 2, 3, 4, 8][(seed // 6) % 6]
    g = torch.Generator().manual_seed(seed)
    own, static = C.owners(L)
    # owner-local indices + a random live residency per rank, as a [4, NL, nloc] float buffer
    import glob
    locown = torch.full((384,), -1, dtype=torch.int64)
    for r in range(4):
        m = json.load(open(glob.glob(C.MAN + '/*-r%d.json' % r)[0]))['layers'][str(L)]
        for j, e in enumerate(m['all_glob']):
            locown[e] = j
    hot = static.clone()
    for r in range(4):
        cand = ((own == r) & ~static).nonzero().flatten()
        hot[cand[torch.randperm(cand.numel(), generator=g)[:21]]] = True
    hb = torch.zeros(4, NL, nloc)
    for e in range(384):
        if hot[e]:
            hb[own[e], L, locown[e]] = 1.0
    ids = torch.stack([torch.randperm(384, generator=g)[:topk] for _ in range(T)]).reshape(-1)
    if seed % 5 == 0:
        ids[-topk:] = -1
    comp, mv, mto = D.plan_ref(ids, own, hot, K, cost) if K > 0 else (own.clone(), torch.tensor([], dtype=torch.int64), torch.tensor([], dtype=torch.int64))
    me = seed % 4
    rsrc_r, src_r, _ = D.routes_ref(ids, own, comp, mv, mto, me, T, topk)
    Nc = 67
    ext = torch.full((384,), -1, dtype=torch.int32); loc = torch.full((384,), -1, dtype=torch.int32)
    for e in range(384):
        if own[e] == me:
            loc[e] = locown[e]
        else:
            ext[e] = 96 + e % 200                 # arbitrary distinct marker: the kernel only copies it
    emap = torch.randint(-67, 50, (nloc,), dtype=torch.int32, generator=g)
    em_ext = torch.empty(384, dtype=torch.int32, device=dev); emo = torch.empty(nloc, dtype=torch.int32, device=dev)
    rsrc = torch.empty(T * topk, dtype=torch.int32, device=dev); src = torch.empty(max(K * T, 1), dtype=torch.int32, device=dev)
    st = torch.zeros(2, dtype=torch.int32, device=dev)
    ops.decbal_plan(ids.to(dev).to(torch.int32 if seed % 2 else torch.int64), own.to(torch.int32).to(dev), locown.to(torch.int32).to(dev),
                    hb.to(dev), L, ext.to(dev), loc.to(dev), emap.to(dev), me, Nc, K, cost[0], cost[1], cost[2], T, topk, em_ext, emo, rsrc, src, st)
    torch.cuda.synchronize()
    exp_em = torch.where(comp == me, torch.where(own == me, loc.long(), ext.long()), torch.full_like(own, -1)).to(torch.int32)
    exp_emo = torch.where(emap >= 0, emap, -1 - (me * Nc + (-1 - emap)))
    ok = (torch.equal(em_ext.cpu(), exp_em) and torch.equal(emo.cpu(), exp_emo) and torch.equal(rsrc.cpu().long(), rsrc_r)
          and torch.equal(src.cpu()[:K * T].long(), src_r) and int(st[0]) == int((mv >= 0).sum()))
    # pack / merge with special values
    H = 128
    down = C.rows(T * topk, H, g, special=True)
    X = torch.empty(K * T, H, dtype=torch.bfloat16, device=dev)
    ops.decbal_pack(down.to(dev), src[:max(K * T, 0)] if K else src[:0], X)
    Xr = D.pack(down, src_r, H)
    ok = ok and torch.equal(X.cpu().view(torch.int16), Xr.view(torch.int16))
    d2 = down.to(dev).contiguous()
    ops.decbal_merge(d2, rsrc, Xr.to(dev) if K else d2[:0])
    mr = D.merge(down, rsrc_r, Xr) if K else torch.where((rsrc_r == -1).unsqueeze(1), down, torch.zeros_like(down))
    ok = ok and torch.equal(d2.cpu().view(torch.int16), mr.view(torch.int16))
    out['cases'] += 1; out['moves'] += int((mv >= 0).sum())
    if not ok:
        out['fail'].append(dict(seed=seed, L=L, T=T, K=K, me=me))
        if len(out['fail']) > 5:
            break
out['seconds'] = round(time.time() - t0, 1)
out['result'] = 'PASS' if not out['fail'] and out['cases'] == 1500 else 'FAIL'
json.dump(out, open(sys.argv[1], 'w'), indent=1)
print(json.dumps(out))
sys.exit(0 if out['result'] == 'PASS' else 1)
