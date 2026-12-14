"""FT94 (Claude 2026-12-12, coordinator idea from Strata PR 5146 review): for each real V4.1 prefill dense GEMM shape
(from the FT90 rocprof grid sizes, per-rank TP shapes, 2048-row slices), enumerate every rocBLAS solution, keep only the ones whose
output is BITWISE equal to torch F.linear (the prod path), and time them. Single GPU. usage: gemm_enum.py OUT.json"""
import ctypes, json, sys, time
import torch
import torch.nn.functional as F

OUT = sys.argv[1]
torch.manual_seed(0)
dev = torch.device('cuda:0')
# (name, M=out_features, N=tokens, K=in_features); FT90: MT64x32 BBS grids 20480/7168/32768/4608/25600/16384 x 64
SHAPES = [('wo_b', 5120, 2048, 2048), ('shared_w2', 5120, 2048, 576), ('wq_a+wkv', 1792, 2048, 5120),
          ('wq_b', 8192, 2048, 1280), ('shared_w13', 1152, 2048, 5120), ('engram_wkv', 6400, 2048, 6144),
          ('idx_wq_b', 4096, 2048, 1280), ('wo_b_4k', 5120, 4096, 2048), ('wq_b_4k', 8192, 4096, 1280)]
x0 = torch.zeros(1, device=dev); F.linear(torch.randn(64, 64, device=dev, dtype=torch.bfloat16), torch.randn(64, 64, device=dev, dtype=torch.bfloat16))
torch.cuda.synchronize()
path = [l.split()[-1] for l in open('/proc/self/maps') if 'librocblas.so' in l][0]
rb = ctypes.CDLL(path)
print('rocblas', path, flush=True)
h = ctypes.c_void_p(); assert rb.rocblas_create_handle(ctypes.byref(h)) == 0
rb.rocblas_set_stream(h, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
T, N_, BF16, F32 = 112, 111, 168, 151
i32 = ctypes.c_int32
alpha = ctypes.c_float(1.0); beta = ctypes.c_float(0.0)
P = lambda t: ctypes.c_void_p(t.data_ptr())


def call(W, X, D, M, N, K, algo, sol):
    return rb.rocblas_gemm_ex(h, T, N_, i32(M), i32(N), i32(K), ctypes.byref(alpha), P(W), BF16, i32(K), P(X), BF16, i32(K),
                              ctypes.byref(beta), P(D), BF16, i32(M), P(D), BF16, i32(M), F32, algo, i32(sol), ctypes.c_uint32(0))


def tm(fn, it=20):
    fn(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(it):
        fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / it * 1e3


res = []
for name, M, N, K in SHAPES:
    W = (torch.randn(M, K, device=dev) * 0.02).to(torch.bfloat16)
    X = torch.randn(N, K, device=dev).to(torch.bfloat16)
    ref = F.linear(X, W)
    # extra seed with a wide dynamic range (exposes accumulation-order changes)
    W2 = (torch.randn(M, K, device=dev) * 0.02).to(torch.bfloat16); X2 = (torch.randn(N, K, device=dev) * 30.0).to(torch.bfloat16)
    ref2 = F.linear(X2, W2)
    # widened route (coordinator/Strata STRATA_RDNA2_SGEMM): bf16->fp32 exact, fp32 GEMM, RNE back to bf16
    widen_eq = torch.equal(F.linear(X.float(), W.float()).bfloat16(), ref) and torch.equal(F.linear(X2.float(), W2.float()).bfloat16(), ref2)
    W32 = W.float()
    t_w_pre = tm(lambda: F.linear(X.float(), W32).bfloat16()); t_w_fly = tm(lambda: F.linear(X.float(), W.float()).bfloat16())
    del W32
    t_ref = tm(lambda: F.linear(X, W))
    D = torch.empty(N, M, device=dev, dtype=torch.bfloat16)
    assert call(W, X, D, M, N, K, 0, 0) == 0
    torch.cuda.synchronize(); std_eq = torch.equal(D, ref)
    n = i32(0)
    args = (h, T, N_, i32(M), i32(N), i32(K), ctypes.byref(alpha), P(W), BF16, i32(K), P(X), BF16, i32(K), ctypes.byref(beta),
            P(D), BF16, i32(M), P(D), BF16, i32(M), F32, 1, ctypes.c_uint32(0))
    st = rb.rocblas_gemm_ex_get_solutions(*args, None, ctypes.byref(n))
    sols = (i32 * max(n.value, 1))()
    rb.rocblas_gemm_ex_get_solutions(*args, sols, ctypes.byref(n))
    rows = []
    for s in list(sols)[:n.value]:
        D.zero_()
        if call(W, X, D, M, N, K, 1, s) != 0:
            continue
        torch.cuda.synchronize()
        eq = torch.equal(D, ref)
        if eq:
            D2 = torch.empty_like(D); call(W2, X2, D2, M, N, K, 1, s); torch.cuda.synchronize(); eq = torch.equal(D2, ref2); del D2
        ms = tm(lambda: call(W, X, D, M, N, K, 1, s)) if eq else None
        rows.append((s, eq, ms))
    exact = sorted([r for r in rows if r[1]], key=lambda r: r[2])
    best = exact[0] if exact else None
    r = dict(name=name, M=M, N=N, K=K, torch_ms=round(t_ref, 3), std_equal_torch=std_eq, n_solutions=n.value, n_tested=len(rows),
             n_bitwise=len(exact), best=(best[0], round(best[2], 3)) if best else None,
             speedup=round(t_ref / best[2], 3) if best else None, widen_fp32_bitwise=widen_eq,
             widen_pre_ms=round(t_w_pre, 3), widen_fly_ms=round(t_w_fly, 3), top5=[(a, round(c, 3)) for a, _, c in exact[:5]])
    print(json.dumps(r), flush=True); res.append(r)
    del W, X, ref, D, W2, X2, ref2; torch.cuda.empty_cache()
json.dump(res, open(OUT, 'w'), indent=1)
print('GEMM_ENUM done', flush=True)
