"""lm_head at decode shape: x BF16 [M, 4096], W BF16 [32320, 4096] (one TP shard of the 129,280 vocab). One GPU, light.
(1) time F.linear(x, W) (production path, BF16 out) and torch.mm(x, W.t(), out_dtype=float32) inside a replayed graph;
(2) is F.linear bit-identical to torch.mm(..., out_dtype=float32).to(bfloat16)?
(3) is kp_mm_stagger2 (exact small-M kernel, any N) bit-identical to the FP32 torch.mm, and its .to(bf16) to F.linear?
    Variants 0..3, M in 1, 2, 4, 8, several value scales. Also times it.
Writes $ARM_OUT/kp-lmhead-bench.json and verdict.json."""
import json, os, sys, time
RUNTIME = '/opt/deepseek-v41/splitk/runtime'
LIB = '/opt/deepseek-v41/kernels/kp_mm/build/s2a1/kp_mm_s2a1.so'
N, K, G = 32320, 4096, 30


def main():
    sys.path.insert(0, RUNTIME); os.chdir(RUNTIME)
    import torch
    import torch.nn.functional as F
    torch.cuda.set_device(0); dev = torch.device('cuda', 0)
    torch.ops.load_library(LIB)
    g = torch.Generator().manual_seed(17)
    out = dict(timing={}, bitwise=[])

    def timeit(name, fn):
        for _ in range(3):
            fn()
        torch.cuda.synchronize(dev)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(G):
                keep = fn()
        best = None
        for _ in range(5):
            torch.cuda.synchronize(dev); t = time.perf_counter(); graph.replay(); torch.cuda.synchronize(dev)
            best = min(best or 1e9, time.perf_counter() - t)
        eager = []
        for _ in range(5):
            torch.cuda.synchronize(dev); t = time.perf_counter(); fn(); torch.cuda.synchronize(dev); eager.append(time.perf_counter() - t)
        out['timing'][name] = dict(graph_us=round(best / G * 1e6, 1), eager_us=round(sorted(eager)[2] * 1e6, 1))
        print(name, out['timing'][name], flush=True)
        del graph, keep

    W = (torch.randn((N, K), generator=g) * 0.02).to(torch.bfloat16).to(dev)
    x4 = torch.randn((4, K), generator=g).to(torch.bfloat16).to(dev)
    timeit('F.linear_bf16_4', lambda: F.linear(x4, W))
    timeit('mm_out_fp32_4', lambda: torch.mm(x4, W.t(), out_dtype=torch.float32))
    for v in range(4):
        timeit('stagger2_v%d_4' % v, lambda v=v: torch.ops.kp_mm_stagger2.mm(x4, W, v))
    x1 = x4[:1].contiguous()
    timeit('F.linear_bf16_1', lambda: F.linear(x1, W))
    for m in (1, 2, 4, 8):
        for trial, (sx, sw) in enumerate(((1.0, 0.02), (30.0, 0.5), (0.01, 0.001))):
            x = (torch.randn((m, K), generator=g) * sx).to(torch.bfloat16).to(dev)
            w = W if trial == 0 else (torch.randn((N, K), generator=g) * sw).to(torch.bfloat16).to(dev)
            lin = F.linear(x, w)
            ref = torch.mm(x, w.t(), out_dtype=torch.float32)
            row = dict(m=m, trial=trial, linear_eq_mmfp32_cast=bool(torch.equal(lin.view(torch.int16), ref.to(torch.bfloat16).view(torch.int16))),
                       linear_vs_cast_diff=int((lin.view(torch.int16) != ref.to(torch.bfloat16).view(torch.int16)).sum().item()))
            for v in range(4):
                s = torch.ops.kp_mm_stagger2.mm(x, w, v)
                row['v%d_eq_mmfp32' % v] = bool(torch.equal(s.view(torch.int32), ref.view(torch.int32)))
                row['v%d_diff_fp32' % v] = int((s.view(torch.int32) != ref.view(torch.int32)).sum().item())
                row['v%d_cast_eq_linear' % v] = bool(torch.equal(s.to(torch.bfloat16).view(torch.int16), lin.view(torch.int16)))
            out['bitwise'].append(row); print(json.dumps(row), flush=True)
            if trial: del w
    arm = os.environ.get('ARM_OUT', '.')
    json.dump(out, open(os.path.join(arm, 'kp-lmhead-bench.json'), 'w'), indent=1)
    json.dump(dict(p2p_gather=True, _run_id=os.environ.get('DSV4_RUN_ID'), _revision=os.environ.get('DSV4_EXPERIMENT_REVISION')),
              open(os.path.join(arm, 'verdict.json'), 'w'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
