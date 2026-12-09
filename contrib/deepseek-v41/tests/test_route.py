"""Single-GPU check of kp_route.prep2 (r3): outputs == prep + torch side work (LRU touch, sorted fp32 weights, arange),
eager and under CUDA-graph replay with changing inputs; plus latency vs the old launches. Usage: test_route3.py <out.json> [lib]"""
import os
import json, sys, time
import torch

OUTJ = sys.argv[1]
lib = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'kernels', 'route', 'build', 'r4', 'kp_route_r4.so')
torch.ops.load_library(lib)
prep, prep2 = torch.ops.kp_route.prep, torch.ops.kp_route.prep2
torch.manual_seed(20261203)
res = dict(library=lib, exact=0, graph=0, latency_us=[])


def old(ids, emap, E, w, touch):
    r = prep(ids, emap, E)
    _l = emap[ids.reshape(-1).long()]
    touch.index_fill_(0, torch.where(_l >= 0, _l, torch.full_like(_l, E)).long(), 1)
    return list(r) + [w.reshape(-1)[r[0]].float(), torch.arange(ids.numel(), dtype=torch.int32, device=ids.device)]


def same(a, b):
    a = list(a)[:9]
    return all(x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y) for x, y in zip(a, b))


for E in (96, 384):
    for wdt in (torch.float32, torch.bfloat16):
        for idt in (torch.int32, torch.int64):
            emap = torch.full((384,), -1, dtype=torch.int32, device='cuda')
            emap[torch.randperm(384, device='cuda')[:E]] = torch.arange(E, dtype=torch.int32, device='cuda')
            for T, k in ((1, 6), (4, 6), (12, 6), (16, 6), (32, 8)):
                ids = torch.randint(384, (T, k), dtype=idt, device='cuda')
                w = torch.rand(T, k, device='cuda').to(wdt)
                for use_touch in (True, False):
                    t1 = torch.randint(0, 2, (E + 1,), dtype=torch.int32, device='cuda'); t2 = t1.clone()
                    want = old(ids, emap, E, w, t1)
                    got = prep2(ids, emap, E, w, t2 if use_touch else None)
                    assert same(got, want), ('eager', E, wdt, idt, T, k)
                    if use_touch:
                        assert torch.equal(t1, t2), ('touch', E, T)
                    res['exact'] += 1
            # graph replay with changing ids / weights / map / touch
            ids = torch.randint(384, (16, 6), dtype=idt, device='cuda'); w = torch.rand(16, 6, device='cuda').to(wdt)
            touch = torch.zeros(E + 1, dtype=torch.int32, device='cuda')
            s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    prep2(ids, emap, E, w, touch)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                cap = prep2(ids, emap, E, w, touch)
            for _ in range(6):
                ids.random_(0, 384); w.copy_(torch.rand(16, 6, device='cuda').to(wdt)); emap.copy_(emap.roll(1)); touch.zero_()
                ref_t = torch.zeros_like(touch)
                want = old(ids, emap, E, w, ref_t)
                g.replay(); torch.cuda.synchronize()
                assert same(cap, want) and torch.equal(touch, ref_t), ('graph', E, wdt, idt)
                res['graph'] += 1


def bench(fn, n=200):
    for _ in range(10):
        fn()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) * 1e6 / n


emap = torch.full((384,), -1, dtype=torch.int32, device='cuda'); emap[::4] = torch.arange(96, dtype=torch.int32, device='cuda')
for T in (1, 4, 16):
    ids = torch.randint(384, (T, 6), dtype=torch.int32, device='cuda'); w = torch.rand(T, 6, device='cuda')
    tch = torch.zeros(97, dtype=torch.int32, device='cuda')
    res['latency_us'].append(dict(tokens=T, old=bench(lambda: old(ids, emap, 96, w, tch)), new=bench(lambda: prep2(ids, emap, 96, w, tch))))
res['pass'] = True

# r4: inv output + fused combine vs the torch combine (scatter, bf16 round, view-sum over topk, cast), eager + graph
comb = dict(cases=0, bad=[])
for H in (4096, 7168, 512):
    for topk in (6, 8):
        for T in range(1, 256 // topk + 1):
            for trial in range(3):
                R = T * topk
                ids = torch.randint(384, (T, topk), dtype=torch.int32, device='cuda'); w = torch.rand(T, topk, device='cuda')
                emap = torch.full((384,), -1, dtype=torch.int32, device='cuda'); emap[::4] = torch.arange(96, dtype=torch.int32, device='cuda')
                p = prep2(ids, emap, 96, w, None)
                order, inv = p[0], p[9]
                assert torch.equal(order[inv], torch.arange(R, device='cuda')), 'inv'
                ds = torch.randn(R, H, device='cuda') * (10.0 ** (trial - 1))
                down = torch.empty(R, H, dtype=torch.bfloat16, device='cuda'); down[order] = ds.to(torch.bfloat16)
                ref = down.float().view(T, topk, -1).sum(dim=1).to(torch.bfloat16)
                out = torch.empty(T, H, dtype=torch.bfloat16, device='cuda')
                torch.ops.kp_route.combine(ds, inv, T, topk, out)
                if not torch.equal(ref.view(torch.int16), out.view(torch.int16)):
                    comb['bad'].append((H, topk, T, trial))
                comb['cases'] += 1
# graph replay with changing ds
T, topk, H = 16, 6, 4096
ds = torch.randn(T * topk, H, device='cuda'); inv = torch.randperm(T * topk, device='cuda'); out = torch.empty(T, H, dtype=torch.bfloat16, device='cuda')
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    torch.ops.kp_route.combine(ds, inv, T, topk, out)
torch.cuda.current_stream().wait_stream(s)
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g, stream=s):
    torch.ops.kp_route.combine(ds, inv, T, topk, out)
for _ in range(8):
    ds.copy_(torch.randn_like(ds)); inv.copy_(torch.randperm(T * topk, device='cuda'))
    order = torch.empty_like(inv); order[inv] = torch.arange(T * topk, device='cuda')
    down = torch.empty(T * topk, H, dtype=torch.bfloat16, device='cuda'); down[order] = ds.to(torch.bfloat16)
    ref = down.float().view(T, topk, -1).sum(dim=1).to(torch.bfloat16)
    g.replay(); torch.cuda.synchronize()
    if not torch.equal(ref.view(torch.int16), out.view(torch.int16)):
        comb['bad'].append(('graph', T))
    comb['cases'] += 1
res['combine'] = dict(cases=comb['cases'], bad=comb['bad'][:20], n_bad=len(comb['bad']))
res['pass'] = res['combine']['n_bad'] == 0
json.dump(res, open(OUTJ, 'w'), indent=1)
print(json.dumps(res), flush=True)
