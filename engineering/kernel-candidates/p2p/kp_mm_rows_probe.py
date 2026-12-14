"""Which small BF16->FP32 torch.mm calls (A[M,4096] x W[N,4096]^T) can the exact stagger kernel take above 4 rows?
For M = 1..16 and N in 64/160/512/1024/2048: BLAS kernel names, bitwise equality of kp_mm_stagger variants 0..3 with
torch.mm(out_dtype=float32), and graph timing at M = 4, 8, 12, 16. One GPU, light. Writes $ARM_OUT/kp-mm-rows.json."""
import json, os, sys, time
RUNTIME = '/opt/deepseek-v41/splitk/runtime'
LIB = '/opt/deepseek-v41/kernels/kp_mm/build/as1/kp_mm_as1.so'
K, G = 4096, 30


def main():
    sys.path.insert(0, RUNTIME); os.chdir(RUNTIME)
    import torch
    from torch.profiler import profile, ProfilerActivity
    torch.cuda.set_device(0); dev = torch.device('cuda', 0)
    torch.ops.load_library(LIB)
    g = torch.Generator().manual_seed(31)
    out = dict(kernels={}, eq={}, timing={})
    for n in (64, 160, 512, 1024, 2048):
        ws = [(torch.randn((n, K), generator=g) * s).to(torch.bfloat16).to(dev) for s in (0.02, 0.5)]
        for m in range(1, 17):
            x = torch.randn((m, K), generator=g).to(torch.bfloat16).to(dev)
            torch.mm(x, ws[0].t(), out_dtype=torch.float32); torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                torch.mm(x, ws[0].t(), out_dtype=torch.float32); torch.cuda.synchronize()
            out['kernels']['%dx%d' % (m, n)] = sorted({e.name[:70] for e in prof.events() if e.device_type.name == 'CUDA'})
            ok = {v: True for v in range(4)}
            for w in ws:
                for sx in (1.0, 30.0, 0.01):
                    x = (torch.randn((m, K), generator=g) * sx).to(torch.bfloat16).to(dev)
                    ref = torch.mm(x, w.t(), out_dtype=torch.float32).view(torch.int32)
                    for v in range(4):
                        ok[v] = ok[v] and bool(torch.equal(torch.ops.kp_mm_stagger.mm(x, w, v).view(torch.int32), ref))
            out['eq']['%dx%d' % (m, n)] = [v for v in range(4) if ok[v]]
        print(n, {k: v for k, v in out['eq'].items() if k.endswith('x%d' % n)}, flush=True)
        for m in (4, 8, 12, 16):
            x = torch.randn((m, K), generator=g).to(torch.bfloat16).to(dev)
            for name, fn in [('blas', lambda: torch.mm(x, ws[0].t(), out_dtype=torch.float32))] + \
                    [('v%d' % v, (lambda v=v: torch.ops.kp_mm_stagger.mm(x, ws[0], v))) for v in range(4)]:
                for _ in range(3):
                    fn()
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for _ in range(G):
                        keep = fn()
                best = 1e9
                for _ in range(5):
                    torch.cuda.synchronize(); t = time.perf_counter(); graph.replay(); torch.cuda.synchronize()
                    best = min(best, time.perf_counter() - t)
                out['timing']['%dx%d:%s' % (m, n, name)] = round(best / G * 1e6, 1)
                del graph, keep
        print('timing', n, {k: v for k, v in out['timing'].items() if ('x%d:' % n) in k}, flush=True)
    arm = os.environ.get('ARM_OUT', '.')
    json.dump(out, open(os.path.join(arm, 'kp-mm-rows.json'), 'w'), indent=1)
    json.dump(dict(p2p_gather=True, _run_id=os.environ.get('DSV4_RUN_ID'), _revision=os.environ.get('DSV4_EXPERIMENT_REVISION')),
              open(os.path.join(arm, 'verdict.json'), 'w'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
