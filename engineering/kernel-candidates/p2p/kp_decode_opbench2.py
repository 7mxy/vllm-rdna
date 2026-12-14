"""Decode kernel candidates, one GPU, light duty: (1) is kp_mm bit-identical to torch.mm(x, W.T, out_dtype=float32)?
(2) in-graph time of kp_mm vs torch.mm; (3) in-graph time of the fused quantize variants (thread-per-block vs wide).
Writes $ARM_OUT/kp-decode-opbench2.json and verdict.json."""
import json, os, sys, time

RUNTIME = '/opt/deepseek-v41/splitk/runtime'
KP = '/opt/deepseek-v41/kernels'
N = 100


def main():
    sys.path.insert(0, RUNTIME); os.chdir(RUNTIME)
    import torch
    torch.cuda.set_device(0); dev = torch.device('cuda', 0)
    torch.ops.load_library(KP + '/kp_mm/build/a1/kp_mm_a1.so')
    torch.ops.load_library(KP + '/fused_qdq/build/a3/kp_fused_qdq_a3.so')
    torch.ops.load_library(KP + '/fused_qdq/build/a5/kp_fused_qdq_a5.so')
    g = torch.Generator().manual_seed(11)
    out = dict(mm_bitwise=[], timing=[])

    def bf16(*shape, scale=1.0):
        return (torch.randn(shape, generator=g) * scale).to(torch.bfloat16).to(dev)

    def timeit(name, fn):
        try:
            for _ in range(3):
                fn()
            torch.cuda.synchronize(dev)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(N):
                    keep = fn()
            torch.cuda.synchronize(dev)
            best = min(_replay(graph, dev) for _ in range(6))
            row = dict(name=name, us_per_call=round(best / N * 1e6, 2))
            del graph, keep
        except Exception as exc:
            row = dict(name=name, error=repr(exc)[:200])
        out['timing'].append(row); print(json.dumps(row), flush=True); time.sleep(0.1)

    def _replay(graph, dev):
        started = time.perf_counter(); graph.replay(); torch.cuda.synchronize(dev)
        return time.perf_counter() - started

    for n in (160, 2048, 512, 64, 1024):
        for trial, (sx, sw) in enumerate(((1.0, 0.02), (30.0, 0.5), (0.01, 0.001), (1.0, 1.0))):
            for m in (4, 1, 8):
                x, w = bf16(m, 4096, scale=sx), bf16(n, 4096, scale=sw)
                ref = torch.mm(x, w.T, out_dtype=torch.float32)
                row = dict(n=n, m=m, trial=trial)
                for variant in (0, 1):
                    got = torch.ops.kp_mm.mm(x, w, variant)
                    row['v%d_equal' % variant] = bool(torch.equal(got.view(torch.int32), ref.view(torch.int32)))
                    row['v%d_diff_elems' % variant] = int((got.view(torch.int32) != ref.view(torch.int32)).sum().item())
                    row['v%d_max_rel' % variant] = float(((got - ref).abs() / ref.abs().clamp_min(1e-30)).max().item())
                out['mm_bitwise'].append(row)
        x, w = bf16(4, 4096), bf16(n, 4096, scale=0.02)
        timeit('torch_mm_4x4096_to_%d' % n, lambda x=x, w=w: torch.mm(x, w.T, out_dtype=torch.float32))
        timeit('kp_mm_v0_4x4096_to_%d' % n, lambda x=x, w=w: torch.ops.kp_mm.mm(x, w, 0))
        timeit('kp_mm_v1_4x4096_to_%d' % n, lambda x=x, w=w: torch.ops.kp_mm.mm(x, w, 1))
    summary = {}
    for variant in (0, 1):
        rows = out['mm_bitwise']
        summary['v%d' % variant] = dict(cases=len(rows), bitwise_equal=sum(r['v%d_equal' % variant] for r in rows),
                                        max_rel=max(r['v%d_max_rel' % variant] for r in rows))
    out['mm_summary'] = summary
    print('MM_SUMMARY', json.dumps(summary), flush=True)

    for shape in ((4, 4096), (4, 1024), (4, 2048), (4, 512), (24, 2048)):
        x = bf16(*shape)
        tag = '%dx%d' % shape
        timeit('qdq_a3_thread_per_block_' + tag, lambda x=x: torch.ops.kp_fused_qdq.qdq(x, 128).to(torch.bfloat16))
        timeit('qdq_a5_variant1_' + tag, lambda x=x: torch.ops.kp_fused_qdq2.qdq(x, 128, 1).to(torch.bfloat16))
        timeit('qdq_a5_wide_' + tag, lambda x=x: torch.ops.kp_fused_qdq2.qdq(x, 128, 2).to(torch.bfloat16))
        timeit('quantize_a3_' + tag, lambda x=x: torch.ops.kp_fused_qdq.quantize(x, 128))
        timeit('quantize_a5_wide_' + tag, lambda x=x: torch.ops.kp_fused_qdq2.quantize(x, 128, 2))
        a = torch.ops.kp_fused_qdq.qdq(x, 128); b = torch.ops.kp_fused_qdq2.qdq(x, 128, 2)
        out.setdefault('qdq_wide_equal', {})[tag] = bool(torch.equal(a.view(torch.int32), b.view(torch.int32)))
    arm = os.environ.get('ARM_OUT', '.')
    json.dump(out, open(os.path.join(arm, 'kp-decode-opbench2.json'), 'w'), indent=1)
    json.dump(dict(p2p_gather=True, _run_id=os.environ.get('DSV4_RUN_ID'), _revision=os.environ.get('DSV4_EXPERIMENT_REVISION')),
              open(os.path.join(arm, 'verdict.json'), 'w'))
    print('QDQ_WIDE_EQUAL', json.dumps(out['qdq_wide_equal']), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
