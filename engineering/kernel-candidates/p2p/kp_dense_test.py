"""Bitwise + timing test of kp_dense.partials vs vLLM ops.gemm_w8a16_fp8_dense (BF16 split-K partials), one GPU, light.
Writes $ARM_OUT/kp-dense-test.json and verdict.json."""
import json, os, sys, time
RUNTIME = '/opt/deepseek-v41/splitk/runtime'
LIB = '/opt/deepseek-v41/kernels/kp_dense/build/d2/kp_dense_d2.so'
SHAPES = ((4096, 1024, 129), (1024, 8192, 64), (4096, 1536, 43), (2048, 4096, 43), (512, 4096, 43))
G = 50


def main():
    sys.path.insert(0, RUNTIME); os.chdir(RUNTIME)
    import torch
    from vllm import _custom_ops as ops
    torch.ops.load_library(LIB)
    torch.cuda.set_device(0); dev = torch.device('cuda', 0)
    g = torch.Generator().manual_seed(53)
    out = dict(eq=[], timing={})
    for k, n, count in SHAPES:
        w = torch.randint(0, 0x7F, (k, n), generator=g, dtype=torch.uint8) | (torch.randint(0, 2, (k, n), generator=g, dtype=torch.uint8) << 7)
        w = w.to(dev)
        sc = (torch.rand((k // 128, n), generator=g) * 0.02 + 0.001).float().to(dev)
        splits = (k + 255) // 256
        for m in (1, 2, 3, 4, 5, 8, 12, 16):
            for trial in range(2):
                a = (torch.randn((m, k), generator=g) * (1 if trial == 0 else 40)).to(torch.bfloat16).to(dev)
                ref = torch.empty((splits, m, n), dtype=torch.float32, device=dev)
                ops.gemm_w8a16_fp8_dense(a, w, sc, ref, 128)
                row = dict(k=k, n=n, m=m, trial=trial)
                for v in range(6):
                    p = torch.empty_like(ref)
                    torch.ops.kp_dense.partials(a, w, sc, p, 128, v)
                    row['v%d' % v] = bool(torch.equal(p.view(torch.int32), ref.view(torch.int32)))
                out['eq'].append(row)
        print(k, n, [r for r in out['eq'] if r['k'] == k and r['n'] == n and not all(r['v%d' % v] for v in range(6))][:3], flush=True)
        for m in (4, 12, 16):
            a = torch.randn((m, k), generator=g).to(torch.bfloat16).to(dev)
            p = torch.empty((splits, m, n), dtype=torch.float32, device=dev)
            fns = [('orig', lambda: ops.gemm_w8a16_fp8_dense(a, w, sc, p, 128))] + \
                  [('v%d' % v, (lambda v=v: torch.ops.kp_dense.partials(a, w, sc, p, 128, v))) for v in range(6)]
            for name, fn in fns:
                for _ in range(3):
                    fn()
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for _ in range(G):
                        fn()
                best = 1e9
                for _ in range(5):
                    torch.cuda.synchronize(); t = time.perf_counter(); graph.replay(); torch.cuda.synchronize()
                    best = min(best, time.perf_counter() - t)
                out['timing']['%dx%d->%d:%s' % (m, k, n, name)] = round(best / G * 1e6, 1)
                del graph
            print('timing', k, n, m, {kk.split(':')[1]: v for kk, v in out['timing'].items() if kk.startswith('%dx%d->%d:' % (m, k, n))}, flush=True)
    out['all_exact'] = {('v%d' % v): all(r['v%d' % v] for r in out['eq']) for v in range(6)}
    print('ALL_EXACT', out['all_exact'], flush=True)
    arm = os.environ.get('ARM_OUT', '.')
    json.dump(out, open(os.path.join(arm, 'kp-dense-test.json'), 'w'), indent=1)
    json.dump(dict(p2p_gather=True, _run_id=os.environ.get('DSV4_RUN_ID'), _revision=os.environ.get('DSV4_EXPERIMENT_REVISION')),
              open(os.path.join(arm, 'verdict.json'), 'w'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
