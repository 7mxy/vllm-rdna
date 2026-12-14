"""GPU test: tiled moe_gemm_h vs moe_gemv_h (reference math) on a real IQ2_XXS expert tensor slice, prefill-like routing.
Usage: test_gemm.py <out.json> <lib>"""
import sys, json, time
sys.path.append('/opt/deepseek-v41/kernels/kp_v41/iq2port/venv/lib/python3.12/site-packages')
import numpy as np, torch
torch.ops.load_library(sys.argv[2])
man = json.load(open('/opt/deepseek-v41/model-storage/models/DeepSeek-V4.1-Flash-1017-IQ2XS-hybrid/kp_iq_manifest.json'))
res = dict(cases=[])
for key, TT in [(k_, t_) for t_ in (512, 2048) for k_ in ('0.w1', '0.w2', '9.w1', '8.w2')]:
    v = man[key]; E, N, RB = v['shape']; K = v['in_features']; tid = v['ggml_type_id']
    mm = np.memmap(v['file'], dtype=np.uint8, mode='r', offset=v['data_offset'], shape=(E, N, RB))
    El = 96
    w = torch.from_numpy(np.ascontiguousarray(mm[:El])).cuda()
    hot = w[:48].contiguous(); cold = w[48:].contiguous()
    emap = torch.tensor(list(range(48)) + [-1 - j for j in range(48)], dtype=torch.int32, device='cuda')
    torch.manual_seed(0)
    T, topk = TT, 6
    nR = T * topk // 4                                     # ~ per-rank share
    exp_of = torch.randint(0, El, (nR,)).sort().values
    x = torch.randn(T, K, device='cuda', dtype=torch.bfloat16)
    tok = torch.randint(0, T, (nR,), dtype=torch.int32, device='cuda')
    sk = exp_of.cuda(); start = torch.ones_like(sk, dtype=torch.bool); start[1:] = sk[1:] != sk[:-1]
    gid = torch.cumsum(start.long(), 0) - 1; pos = torch.arange(nR, device='cuda')
    ge = torch.full((nR,), El, dtype=torch.int64, device='cuda').scatter_(0, gid, sk).int()
    gb = torch.full((nR,), nR, dtype=torch.int64, device='cuda').scatter_reduce_(0, gid, pos, 'amin').int()
    gn = torch.zeros(nR, dtype=torch.int64, device='cuda').scatter_reduce_(0, gid, pos + 1, 'amax').int()
    yr = torch.zeros(nR, N, device='cuda'); ops = torch.ops.kp_iq
    ops.moe_gemv_h(x, hot, cold, emap, tid, K, ge, gb, gn, tok, yr, 64)
    ys = []
    for _ in range(3):
        y = torch.zeros(nR, N, device='cuda'); ops.moe_gemm_h(x, hot, cold, emap, tid, K, ge, gb, gn, tok, y, 8); ys.append(y)
    det = all(torch.equal(ys[0], q) for q in ys[1:])
    rel = float((ys[0] - yr).norm() / yr.norm())
    def bench(f):
        for _ in range(2): f()
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(5): f()
        torch.cuda.synchronize(); return (time.perf_counter() - t0) / 5 * 1e3
    tv = bench(lambda: ops.moe_gemv_h(x, hot, cold, emap, tid, K, ge, gb, gn, tok, yr, 64))
    tg = bench(lambda: ops.moe_gemm_h(x, hot, cold, emap, tid, K, ge, gb, gn, tok, ys[0], 8))
    tg16 = bench(lambda: ops.moe_gemm_h(x, hot, cold, emap, tid, K, ge, gb, gn, tok, ys[0], 16))
    tg32 = bench(lambda: ops.moe_gemm_h(x, hot, cold, emap, tid, K, ge, gb, gn, tok, ys[0], 32))
    c = dict(key=key, T=T, type=v['ggml_type'], N=N, K=K, routes=nR, rel_err_vs_gemv=rel, deterministic=det, gemv_ms=round(tv, 2), gemm_ms=round(tg, 2),
             speedup=round(tv / tg, 2), gemm16_ms=round(tg16, 2), gemm32_ms=round(tg32, 2), gemm_tflops=round(2 * nR * N * K / tg / 1e9, 2))
    res['cases'].append(c); print(json.dumps(c), flush=True)
res['pass'] = all(c['deterministic'] and c['rel_err_vs_gemv'] < 1e-5 for c in res['cases'])
json.dump(res, open(sys.argv[1], 'w'), indent=1); print('PASS' if res['pass'] else 'FAIL')
