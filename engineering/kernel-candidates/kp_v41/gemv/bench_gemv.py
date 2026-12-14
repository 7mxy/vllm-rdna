"""Single-GPU micro-benchmark: kp_gemv vs F.linear (rocBLAS) on V4.1 decode shapes. Error vs fp64, determinism, time."""
import json, sys, time, torch, torch.nn.functional as F
torch.ops.load_library(sys.argv[1]); out = sys.argv[2]
dev = 'cuda'; torch.manual_seed(0)
shapes = [(5120, 1152), (5120, 1792), (5120, 32), (5120, 32320), (1280, 4096), (1280, 8192), (2048, 5120), (576, 5120),
          (6144, 6400), (512, 128), (4096, 1024), (20480, 24), (5120, 24)]
res = []
def t(fn, it=50):
    for _ in range(5): fn()
    torch.cuda.synchronize(); s = time.perf_counter()
    for _ in range(it): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - s) / it * 1e3
for K, N in shapes:
    for M in (1, 2, 4, 8):
        for dt in ((torch.bfloat16, torch.bfloat16),) if N != 24 else ((torch.float32, torch.float32),):
            x = torch.randn(M, K, device=dev).to(dt[0]); w = (torch.randn(N, K, device=dev) / K ** 0.5).to(dt[1])
            od = 0
            ref = (x.double() @ w.double().t())
            a = torch.ops.kp_gemv.gemv(x, w, None, od); b = torch.ops.kp_gemv.gemv(x, w, None, od)
            r = F.linear(x, w)
            det = bool(torch.equal(a, b))
            e_k = (a.double() - ref).abs().max().item(); e_r = (r.double() - ref).abs().max().item()
            tk = t(lambda: torch.ops.kp_gemv.gemv(x, w, None, od)); tr = t(lambda: F.linear(x, w))
            gb = N * K * w.element_size() / 1e9
            res.append(dict(K=K, N=N, M=M, dtype=str(dt[0]), det=det, err_kp=e_k, err_rocblas=e_r, ms_kp=round(tk, 4), ms_rocblas=round(tr, 4),
                            speedup=round(tr / tk, 2), kp_GBs=round(gb / tk * 1e3, 1), rocblas_GBs=round(gb / tr * 1e3, 1)))
            print(json.dumps(res[-1]), flush=True)
json.dump(res, open(out, 'w'), indent=1)
print('SUMMARY all_det=%s worst_err_ratio=%.2f mean_speedup=%.2f' % (all(r['det'] for r in res), max(r['err_kp'] / max(r['err_rocblas'], 1e-12) for r in res), sum(r['speedup'] for r in res) / len(res)))
