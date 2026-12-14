"""G15 (2026-12-11): kp_mhc m4 variants vs the prod kernel path (same .so, env-selected): bitwise on all 4 outputs + timing."""
import os, sys, json, torch
lib, out = sys.argv[1:3]
torch.ops.load_library(lib)
dev = torch.device('cuda', 0); torch.manual_seed(0)
H = 5120; res = []
fn = (torch.randn(24, 4 * H, device=dev) * 0.02).contiguous()
sc = torch.tensor([0.7, 0.9, 1.1], device=dev); bs = torch.randn(24, device=dev) * 0.1
def run(r, pm):
    return torch.ops.kp_mhc.mhc_pre_delayed(r, fn, sc, bs, 1e-6, 1e-6, 1e-6, 2.0, 20, pm)
def mode(m):
    for k in ('KP_MHC_UNROLL', 'KP_MHC_SPLIT3', 'KP_MHC_SPLIT', 'KP_MHC_SPLIT4', 'KP_MHC_FINISH1'): os.environ.pop(k, None)
    for k in (m or '').split('+'):
        if k: os.environ[k] = '1'
for T in (1, 2, 4, 5, 8, 12, 16):
    for trial in range(3):
        r = (torch.randn(T, 4, H, device=dev) * (1 + trial)).to(torch.bfloat16).contiguous()
        pm = torch.rand(T, 4, device=dev) if trial != 2 else None
        mode(None); ref = run(r, pm)
        row = dict(T=T, trial=trial)
        for m in ('KP_MHC_UNROLL', 'KP_MHC_SPLIT4', 'KP_MHC_SPLIT4+KP_MHC_FINISH1'):
            mode(m); got = run(r, pm)
            row[m] = all(torch.equal(a.view(-1).view(torch.int32) if a.dtype == torch.float32 else a.view(-1).view(torch.int16),
                                     b.view(-1).view(torch.int32) if b.dtype == torch.float32 else b.view(-1).view(torch.int16)) for a, b in zip(ref, got))
        if trial == 0:
            for m in (None, 'KP_MHC_UNROLL', 'KP_MHC_SPLIT4', 'KP_MHC_SPLIT4+KP_MHC_FINISH1'):
                mode(m)
                for _ in range(20): run(r, pm)
                g = torch.cuda.CUDAGraph(); s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    run(r, pm)
                    with torch.cuda.graph(g):
                        for _ in range(50): run(r, pm)
                torch.cuda.current_stream().wait_stream(s)
                e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
                g.replay(); torch.cuda.synchronize(); e0.record()
                for _ in range(10): g.replay()
                e1.record(); torch.cuda.synchronize()
                row['us_' + (m or 'prod')] = round(e0.elapsed_time(e1) * 1000 / 500, 2)
        res.append(row); print(json.dumps(row), flush=True)
json.dump(res, open(out, 'w'), indent=1)
print('ALL_BITWISE', all(all(v for k, v in r.items() if k.startswith('KP_')) for r in res))
