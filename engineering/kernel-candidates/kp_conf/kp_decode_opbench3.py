"""Attribution of the row-independent decode cost on the CURRENT J35 kernels. One GPU (device 0), light duty, no model.
Each op is captured N times into a CUDA graph and the replay timed (as prod runs it). For every op: M = 1, 4, 16 rows.
Dense FP8 also gets a size scan (K and N varied) to separate per-launch latency from weight bandwidth.
Writes $ARM_OUT/kp-decode-opbench3.json."""
import json, os, sys, time
KP = '/opt/deepseek-v41/kernels'
N = int(os.environ.get('KP_OPBENCH_N', '100'))


def main():
    import torch
    from vllm import _custom_ops as ops
    torch.cuda.set_device(0); dev = torch.device('cuda', 0)
    torch.ops.load_library(KP + '/fused_qdq/build/a5/kp_fused_qdq_a5.so')
    torch.ops.load_library(KP + '/kp_mm/build/as1/kp_mm_as1.so')
    torch.ops.load_library(KP + '/prod-j26/kp_mm_sqa1.so')
    torch.ops.load_library(KP + '/prod-j33/kp_dense_d2.so')
    g = torch.Generator().manual_seed(5)
    rows = []

    def bf16(*shape, scale=1.0):
        return (torch.randn(shape, generator=g) * scale).to(torch.bfloat16).to(dev)

    def timeit(name, fn, **meta):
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
            for _ in range(8):
                t = time.perf_counter(); graph.replay(); torch.cuda.synchronize(dev)
                e = time.perf_counter() - t; best = e if best is None else min(best, e)
            row = dict(name=name, us=round(best / N * 1e6, 2), **meta)
            del graph, keep
        except Exception as exc:
            row = dict(name=name, error=repr(exc)[:240], **meta)
        rows.append(row); print(json.dumps(row), flush=True); time.sleep(0.15)

    def dense_case(m, k, n, count, tag):
        x = bf16(m, k)
        weight = torch.randint(0, 0x78, (k, n), generator=g, dtype=torch.uint8).to(dev)
        scales = (torch.rand((k // 128, n), generator=g) * 0.02 + 0.001).to(torch.float32).to(dev)
        tiles = (k + 255) // 256
        use_kp = 9 <= m <= 16 and (k, n) in {(1024, 8192), (2048, 4096), (4096, 1536)}

        def gemm(q, partials):
            if use_kp:
                torch.ops.kp_dense.partials(q, weight, scales, partials, 128, 0)
            else:
                ops.gemm_w8a16_fp8_dense(q, weight, scales, partials, 128)

        def full():
            q = torch.ops.kp_fused_qdq2.qdq(x, 128, 2).to(torch.bfloat16)
            partials = torch.empty((tiles, m, n), dtype=torch.float32, device=dev)
            gemm(q, partials)
            return partials.sum(dim=0).to(torch.bfloat16)
        q0 = torch.ops.kp_fused_qdq2.qdq(x, 128, 2).to(torch.bfloat16)
        p0 = torch.empty((tiles, m, n), dtype=torch.float32, device=dev)

        def gemm_only():
            gemm(q0, p0); return p0
        meta = dict(cls='dense', m=m, k=k, n=n, per_step=count, weight_mb=round(k * n / 2**20, 2), tag=tag)
        timeit('dense_full_%dx%d_to_%d' % (m, k, n), full, part='full', **meta)
        timeit('dense_gemm_%dx%d_to_%d' % (m, k, n), gemm_only, part='gemm', **meta)

    for m in (1, 4, 16):
        for k, n, count in ((4096, 1024, 129), (1024, 8192, 64), (4096, 1536, 43), (2048, 4096, 43), (512, 4096, 43)):
            dense_case(m, k, n, count, 'census')
    for k in (512, 1024, 2048):            # K scan at N=1024 (4096 is in the census set)
        dense_case(4, k, 1024, 0, 'kscan')
    for n in (256, 4096, 8192):            # N scan at K=4096
        dense_case(4, 4096, n, 0, 'nscan')

    for m in (1, 4, 16):
        x = bf16(m, 4096)
        for n, count in ((160, 43), (2048, 21), (512, 21), (64, 42), (1024, 20)):
            w = bf16(n, 4096, scale=0.02)
            if m > 12 and n == 2048:
                timeit('mm_blas_%dx4096_to_%d' % (m, n), lambda w=w, x=x: torch.mm(x, w.T, out_dtype=torch.float32),
                       cls='mm', m=m, n=n, per_step=count)
            else:
                v = 0 if n == 64 or (m <= 4 and n == 160) else 3
                timeit('mm_stagger_%dx4096_to_%d_v%d' % (m, n, v), lambda w=w, x=x, v=v: torch.ops.kp_mm_stagger.mm(x, w, v),
                       cls='mm', m=m, n=n, per_step=count)
        w = bf16(32320, 4096, scale=0.02)
        timeit('lm_head_seq_%dx4096_to_32320' % m, lambda w=w, x=x: torch.ops.kp_mm_seq.mm(x, w, 1), cls='lm_head', m=m, per_step=2)
        a, b = bf16(m, 4096), bf16(m, 4096)
        timeit('add_bf16_%dx4096' % m, lambda a=a, b=b: a + b, cls='elementwise', m=m, per_step=0)
        timeit('quantize_wide_%dx4096' % m, lambda a=a: torch.ops.kp_fused_qdq2.quantize(a, 128, 2), cls='quantize', m=m, per_step=86)

    out = os.environ.get('ARM_OUT', '.')
    json.dump(dict(n=N, rows=rows), open(os.path.join(out, 'kp-decode-opbench3.json'), 'w'), indent=1)
    for m in (1, 4, 16):
        tot = {}
        for r in rows:
            if r.get('m') == m and 'us' in r and r.get('per_step') and r.get('part', 'full') == 'full' and r.get('tag', 'census') == 'census':
                tot[r['cls']] = tot.get(r['cls'], 0) + r['us'] * r['per_step'] / 1e3
        print('MS_PER_STEP m=%d' % m, json.dumps({k: round(v, 2) for k, v in tot.items()}), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
