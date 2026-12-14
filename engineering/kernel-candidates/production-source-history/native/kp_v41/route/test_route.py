"""Single-GPU routing correctness, changed-input graph replay, and latency.

Run only under the performance lock, with production stopped by window_tune.sh.
No model weights or multi-GPU workload are used.
"""
import json
import sys
import time
import torch


def reference(ids, expert_map, E):
    flat = ids.reshape(-1).long()
    local = expert_map[flat].long() if expert_map is not None else flat
    key = torch.where(local >= 0, local, torch.full_like(local, E))
    order = torch.sort(key, stable=True).indices
    count = torch.zeros(E + 1, dtype=torch.int64, device=ids.device)
    count.scatter_add_(0, key, torch.ones_like(key))
    count = count[:E]
    off = torch.zeros(E + 1, dtype=torch.int32, device=ids.device)
    off[1:] = count.cumsum(0).int()
    tok = (order // ids.shape[1]).int()
    R = ids.numel()
    if R == 0:
        empty = torch.empty(0, dtype=torch.int32, device=ids.device)
        return [order, tok, count, off, empty, empty.clone(), empty.clone()]
    sk = key[order]
    start = torch.ones_like(sk, dtype=torch.bool)
    start[1:] = sk[1:] != sk[:-1]
    gid = start.long().cumsum(0) - 1
    pos = torch.arange(R, dtype=torch.int64, device=ids.device)
    ge = torch.full((R,), E, dtype=torch.int64, device=ids.device).scatter_(0, gid, sk).int()
    gb = torch.full((R,), R, dtype=torch.int64, device=ids.device).scatter_reduce_(0, gid, pos, 'amin').int()
    gn = torch.zeros(R, dtype=torch.int64, device=ids.device).scatter_reduce_(0, gid, pos + 1, 'amax').int()
    return [order, tok, count, off, ge, gb, gn]


def check(actual, expected):
    for name, got, want in zip(('order', 'tokens', 'counts', 'offsets', 'experts', 'begin', 'end'), actual, expected):
        assert got.dtype == want.dtype and got.shape == want.shape, name
        assert torch.equal(got, want), name


def bench(fn, iterations=100):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    begin = time.perf_counter()
    for _ in range(iterations):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - begin) * 1e6 / iterations


def main():
    out, lib = sys.argv[1:3]
    torch.ops.load_library(lib)
    torch.manual_seed(20261123)
    prep = torch.ops.kp_route.prep
    results = dict(library=lib, device=torch.cuda.get_device_name(0), exact_cases=0, graph_cases=0, latency_us=[])
    for E in (1, 96, 384):
        for dtype in (torch.int32, torch.int64):
            for mapped in (False, True):
                expert_map = None
                if mapped:
                    expert_map = torch.full((E * 4,), -1, dtype=dtype, device='cuda')
                    expert_map[torch.randperm(E * 4, device='cuda')[:E]] = torch.arange(E, dtype=dtype, device='cuda')
                for T, k in ((0, 6), (1, 6), (4, 6), (12, 6), (16, 6), (32, 6), (32, 8)):
                    for pattern in ('random', 'one', 'reverse'):
                        ids = torch.randint(E * (4 if mapped else 1), (T, k), dtype=dtype, device='cuda')
                        if pattern == 'one':
                            ids.fill_(0)
                        elif pattern == 'reverse':
                            ids = ids.sort(dim=-1, descending=True).values
                        want = reference(ids, expert_map, E)
                        for _ in range(3):
                            check(prep(ids, expert_map, E), want)
                        results['exact_cases'] += 1
                # Input buffers change on replay: catches frozen IDs/maps and scratch reuse.
                ids = torch.randint(E * (4 if mapped else 1), (16, 6), dtype=dtype, device='cuda')
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        prep(ids, expert_map, E)
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    captured = prep(ids, expert_map, E)
                for _ in range(5):
                    ids.random_(0, E * (4 if mapped else 1))
                    if mapped:
                        expert_map.copy_(expert_map.roll(1))
                    graph.replay()
                    check(captured, reference(ids, expert_map, E))
                    results['graph_cases'] += 1
    E = 96
    expert_map = torch.full((384,), -1, dtype=torch.int32, device='cuda')
    expert_map[::4] = torch.arange(E, dtype=torch.int32, device='cuda')
    for T in (1, 4, 12, 16, 32):
        ids = torch.randint(384, (T, 6), device='cuda')
        results['latency_us'].append(dict(tokens=T, routes=T * 6,
            torch=bench(lambda: reference(ids, expert_map, E)),
            fused=bench(lambda: prep(ids, expert_map, E))))
    # Check the group bound through the real exact GEMV consumers, including
    # hot/cold experts and the non-local sentinel, for every supported IQ type.
    from pathlib import Path
    torch.ops.load_library(str(Path(__file__).resolve().parents[1] / 'iq2port/kern/build/k11/kp_iq_k11.so'))
    results['bounded_groups'] = []
    T, K, N = 2048, 256, 64
    ids = torch.randint(384, (T, 6), device='cuda')
    order, tok, count, off, ge, gb, gn = reference(ids, expert_map, E)
    emap = torch.arange(E, dtype=torch.int32, device='cuda')
    emap[48:] = -1 - torch.arange(48, dtype=torch.int32, device='cuda')
    x = torch.randn(T, K, dtype=torch.bfloat16, device='cuda')
    for kind, rowbytes in ((16, 66), (17, 74), (22, 82), (18, 98)):
        weights = torch.randint(256, (E, N, rowbytes), dtype=torch.uint8, device='cuda')
        weights[:, :, 0] = 0
        weights[:, :, 1] = 0x3c  # finite half-precision scale 1.0
        hot, cold = weights[:48].contiguous(), weights[48:].contiguous()
        for kernel, args in ((torch.ops.kp_iq.moe_gemv_h, (16,)), (torch.ops.kp_iq.moe_gemv_hs, ())):
            old = torch.zeros(ids.numel(), N, device='cuda')
            new = torch.zeros_like(old)
            def full():
                kernel(x, hot, cold, emap, kind, K, ge, gb, gn, tok, old, *args)
            def bounded():
                kernel(x, hot, cold, emap, kind, K, ge[:E + 1], gb[:E + 1], gn[:E + 1], tok, new, *args)
            full()
            bounded()
            assert torch.equal(old.view(torch.uint8), new.view(torch.uint8)), ('bounded GEMV', kind, str(kernel))
            results['bounded_groups'].append(dict(type=kind, kernel=str(kernel),
                full_us=bench(full, 10), bounded_us=bench(bounded, 10), exact=True))
    results['pass'] = True
    with open(out, 'w') as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results), flush=True)


if __name__ == '__main__':
    main()
