"""Bitwise + timing test of kp_mm_seq (exact replacement for the BF16-out lm_head F.linear) on one GPU, light duty.
For M = 1..16, several scales, two W draws: kernel names of F.linear, equality of kp_mm_seq v0/v1 with F.linear, and
graph-replay timing at M = 1, 4, 8, 16. Writes $ARM_OUT/kp-lmhead-seq.json and verdict.json."""
import json, os, sys, time
RUNTIME = '/opt/deepseek-v41/splitk/runtime'
LIB = '/opt/deepseek-v41/kernels/kp_mm/build/sqa1/kp_mm_sqa1.so'
N, K, G = 32320, 4096, 30


def main():
    sys.path.insert(0, RUNTIME); os.chdir(RUNTIME)
    import torch
    import torch.nn.functional as F
    from torch.profiler import profile, ProfilerActivity
    torch.cuda.set_device(0); dev = torch.device('cuda', 0)
    torch.ops.load_library(LIB)
    g = torch.Generator().manual_seed(29)
    out = dict(kernels={}, bitwise=[], timing={})
    Ws = [(torch.randn((N, K), generator=g) * s).to(torch.bfloat16).to(dev) for s in (0.02, 0.3)]
    for m in range(1, 17):
        x = torch.randn((m, K), generator=g).to(torch.bfloat16).to(dev)
        F.linear(x, Ws[0]); torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            F.linear(x, Ws[0]); torch.cuda.synchronize()
        out['kernels'][m] = sorted({e.name[:90] for e in prof.events() if e.device_type.name == 'CUDA'})
        for wi, W in enumerate(Ws):
            for sx in (1.0, 20.0, 0.05):
                x = (torch.randn((m, K), generator=g) * sx).to(torch.bfloat16).to(dev)
                lin = F.linear(x, W).view(torch.int16)
                row = dict(m=m, w=wi, sx=sx)
                for v in (0, 1):
                    s = torch.ops.kp_mm_seq.mm(x, W, v).view(torch.int16)
                    row['v%d_diff' % v] = int((s != lin).sum())
                out['bitwise'].append(row)
        print(m, out['kernels'][m], [r for r in out['bitwise'] if r['m'] == m and (r['v0_diff'] or r['v1_diff'])][:3], flush=True)
    W = Ws[0]
    for m in (1, 4, 8, 16):
        x = torch.randn((m, K), generator=g).to(torch.bfloat16).to(dev)
        for name, fn in (('linear', lambda: F.linear(x, W)), ('seq_v0', lambda: torch.ops.kp_mm_seq.mm(x, W, 0)),
                         ('seq_v1', lambda: torch.ops.kp_mm_seq.mm(x, W, 1))):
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
            out['timing']['%s_m%d' % (name, m)] = round(best / G * 1e6, 1)
            del graph, keep
        print('timing', m, {k: v for k, v in out['timing'].items() if k.endswith('_m%d' % m)}, flush=True)
    out['all_exact_v0'] = all(r['v0_diff'] == 0 for r in out['bitwise'])
    out['all_exact_v1'] = all(r['v1_diff'] == 0 for r in out['bitwise'])
    arm = os.environ.get('ARM_OUT', '.')
    json.dump(out, open(os.path.join(arm, 'kp-lmhead-seq.json'), 'w'), indent=1)
    json.dump(dict(p2p_gather=True, _run_id=os.environ.get('DSV4_RUN_ID'), _revision=os.environ.get('DSV4_EXPERIMENT_REVISION')),
              open(os.path.join(arm, 'verdict.json'), 'w'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
