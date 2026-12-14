"""Single-GPU check of kp_route.prep2 (r3): outputs == prep + torch side work (LRU touch, sorted fp32 weights, arange),
eager and under CUDA-graph replay with changing inputs; plus latency vs the old launches. Usage: test_route3.py <out.json> [lib]"""
import json, sys, time
import torch

out = sys.argv[1]
lib = sys.argv[2] if len(sys.argv) > 2 else '/opt/deepseek-v41/kernels/kp_v41/route/build/r3/kp_route_r3.so'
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
json.dump(res, open(out, 'w'), indent=1)
print(json.dumps(res), flush=True)
