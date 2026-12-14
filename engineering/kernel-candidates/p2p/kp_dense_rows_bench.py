"""Dense FP8 linear cost vs rows (4/8/12/16), derived from kp_decode_opbench.py. Per-kernel GPU time of the ops in one 4-row decode step, measured the way production runs them: inside a replayed graph.

For each (op, shape) from the decode census (retrieval-j16kt5/kp-census-*-t4-*.json) the op sequence is captured N times
into a torch.cuda.CUDAGraph and the replay is timed (synchronised), so the number is pure GPU launch + execution with no
Python dispatch. One GPU (device 0), tiny tensors, light duty. Writes $ARM_OUT/kp-decode-opbench.json and verdict.json.

Per-step counts come from the census; ms_per_step = us_per_call * count / 1000 gives each family's share of the
~93 ms that the 87 graph segments take per decode step.
"""
import json
import os
import sys
import time

RUNTIME = '/opt/deepseek-v41/splitk/runtime'
KP = '/opt/deepseek-v41/kernels'
N = int(os.environ.get('KP_OPBENCH_N', '100'))


def main():
    sys.path.insert(0, KP)
    sys.path.insert(0, RUNTIME)
    os.chdir(RUNTIME)
    import torch
    from vllm import _custom_ops as ops
    import kp_fused_qdq as fq
    fq.load_library()
    dev = torch.device('cuda', 0)
    torch.cuda.set_device(0)
    g = torch.Generator(device='cpu').manual_seed(3)
    rows = []

    def bf16(*shape, scale=1.0):
        return (torch.randn(shape, generator=g) * scale).to(torch.bfloat16).to(dev)

    def timeit(name, count, fn, note=''):
        try:
            for _ in range(3):
                fn()
            torch.cuda.synchronize(dev)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(N):
                    keep = fn()
            torch.cuda.synchronize(dev)
            best = None
            for _ in range(6):
                started = time.perf_counter()
                graph.replay()
                torch.cuda.synchronize(dev)
                elapsed = time.perf_counter() - started
                best = elapsed if best is None else min(best, elapsed)
            us = best / N * 1e6
            rows.append(dict(name=name, per_step=count, us_per_call=round(us, 2), ms_per_step=round(us * count / 1e3, 2), note=note))
            del graph, keep
        except Exception as exc:
            rows.append(dict(name=name, per_step=count, error=repr(exc)[:300]))
        print(json.dumps(rows[-1]), flush=True)
        time.sleep(0.2)

    # --- dense FP8 linears: (rows, K, N, count) as in the census -----------------------------------------------
    for m0, k, n, count in ((4, 4096, 1024, 129), (4, 1024, 8192, 64), (4, 4096, 1536, 43), (4, 2048, 4096, 43), (4, 512, 4096, 43)):
     for m in (4, 8, 12, 16):
         x = bf16(m, k)
         weight = torch.randint(0, 0x78, (k, n), generator=g, dtype=torch.uint8).to(dev)
         scales = (torch.rand((k // 128, n), generator=g) * 0.02 + 0.001).to(torch.float32).to(dev)
         tiles = (k + 255) // 256
         tag = 'dense_%dx%d_to_%d' % (m, k, n)

         def gemm_only(x=x, weight=weight, scales=scales, tiles=tiles, m=m, n=n):
             q = torch.ops.kp_fused_qdq.qdq(x, 128).to(torch.bfloat16)
             partials = torch.empty((tiles, m, n), dtype=torch.float32, device=dev)
             ops.gemm_w8a16_fp8_dense(q, weight, scales, partials, 128)
             return partials

         def full(x=x, weight=weight, scales=scales, tiles=tiles, m=m, n=n):
             q = torch.ops.kp_fused_qdq.qdq(x, 128).to(torch.bfloat16)
             partials = torch.empty((tiles, m, n), dtype=torch.float32, device=dev)
             ops.gemm_w8a16_fp8_dense(q, weight, scales, partials, 128)
             return partials.sum(dim=0).to(torch.bfloat16)

         def qdq_only(x=x):
             return torch.ops.kp_fused_qdq.qdq(x, 128).to(torch.bfloat16)

         timeit(tag + ':full_linear(qdq+gemm+sum+cast)', count, full)
         timeit(tag + ':qdq+gemm', count, gemm_only)
         timeit(tag + ':qdq+cast', count, qdq_only)

    total = 0
    out_dir = os.environ.get('ARM_OUT', '.')
    json.dump(dict(n=N, rows=rows), open(os.path.join(out_dir, 'kp-dense-rows.json'), 'w'), indent=1)
    json.dump(dict(p2p_gather=True, _run_id=os.environ.get('DSV4_RUN_ID'), _revision=os.environ.get('DSV4_EXPERIMENT_REVISION')),
              open(os.path.join(out_dir, 'verdict.json'), 'w'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
