"""Per-kernel GPU time of the ops in one 4-row decode step, measured the way production runs them: inside a replayed graph.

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
    for m, k, n, count in ((4, 4096, 1024, 129), (4, 1024, 8192, 64), (4, 4096, 1536, 43), (4, 2048, 4096, 43), (4, 512, 4096, 43)):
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

    # --- plain matmuls (router gate, indexer projections): torch.mm(x_bf16, W.T, out_dtype=float32) --------------
    x = bf16(4, 4096)
    for n, count in ((160, 43), (2048, 21), (512, 21), (64, 42), (1024, 20)):
        w = bf16(n, 4096, scale=0.02)
        try:
            torch.mm(x, w.T, out_dtype=torch.float32)
            timeit('mm_bf16_4x4096_to_%d_out_fp32' % n, count, lambda w=w: torch.mm(x, w.T, out_dtype=torch.float32))
        except Exception:
            timeit('mm_bf16_4x4096_to_%d' % n, count, lambda w=w: torch.mm(x, w.T))
    xf, wf = x.float(), bf16(2048, 4096, scale=0.02).float()
    timeit('mm_fp32_4x4096_to_2048', 0, lambda: torch.mm(xf, wf.T), note='reference only')

    # --- norms and small elementwise families --------------------------------------------------------------------
    weight = bf16(4096)
    out = torch.empty((4, 4096), dtype=torch.bfloat16, device=dev)
    timeit('rms_norm_4x4096', 87, lambda: ops.rms_norm(out, x, weight, 1e-6))
    act = bf16(24, 2048)
    timeit('silu_24x2048', 43, lambda: torch.nn.functional.silu(act.float()))
    timeit('quantize_24x2048', 43, lambda: torch.ops.kp_fused_qdq.quantize(act, 128))
    timeit('quantize_4x4096', 43, lambda: torch.ops.kp_fused_qdq.quantize(x, 128))
    e = bf16(4, 6, 4096)
    timeit('sum_4x6x4096_dim1', 43, lambda: e.float().sum(dim=1))
    logits = torch.randn((4, 160), generator=g).to(dev)
    timeit('topk6_4x160', 40, lambda: torch.topk(logits, 6, dim=-1))
    idx = torch.randint(0, 100000, (4, 512), generator=g).to(dev)
    timeit('sort_4x512', 21, lambda: torch.sort(idx, dim=-1))
    a, b = bf16(4, 4096), bf16(4, 4096)
    timeit('add_bf16_4x4096', 86, lambda: a + b, note='one generic elementwise kernel')
    timeit('to_fp32_4x4096', 0, lambda: a.float(), note='one cast kernel, reference')
    timeit('empty_alloc_4x4096', 0, lambda: torch.empty((4, 4096), device=dev), note='allocation only, no kernel')

    total = round(sum(r.get('ms_per_step', 0) for r in rows if ':qdq' not in r['name']), 2)
    out_dir = os.environ.get('ARM_OUT', '.')
    json.dump(dict(n=N, rows=rows, covered_ms_per_step=total), open(os.path.join(out_dir, 'kp-decode-opbench.json'), 'w'), indent=1)
    json.dump(dict(p2p_gather=True, _run_id=os.environ.get('DSV4_RUN_ID'), _revision=os.environ.get('DSV4_EXPERIMENT_REVISION')),
              open(os.path.join(out_dir, 'verdict.json'), 'w'))
    print('COVERED_MS_PER_STEP', total, flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
