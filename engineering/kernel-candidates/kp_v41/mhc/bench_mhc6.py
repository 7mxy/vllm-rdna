"""G16: time split of kp_mhc SPLIT4 (partial only vs full) at T=4/8, graph-replayed."""
import os, sys, json, torch
lib, out = sys.argv[1:3]
torch.ops.load_library(lib)
dev = torch.device('cuda', 0); torch.manual_seed(0); H = 5120
fn = (torch.randn(24, 4 * H, device=dev) * 0.02).contiguous(); sc = torch.tensor([0.7, 0.9, 1.1], device=dev); bs = torch.randn(24, device=dev) * 0.1
res = {}
for T in (1, 4, 8):
    r = torch.randn(T, 4, H, device=dev).to(torch.bfloat16).contiguous(); pm = torch.rand(T, 4, device=dev)
    for m in ('KP_MHC_SPLIT4', 'KP_MHC_SPLIT4+KP_MHC_DEBUG_PARTIAL_ONLY', ''):
        for k in ('KP_MHC_SPLIT4', 'KP_MHC_DEBUG_PARTIAL_ONLY'): os.environ.pop(k, None)
        for k in m.split('+'):
            if k: os.environ[k] = '1'
        f = lambda: torch.ops.kp_mhc.mhc_pre_delayed(r, fn, sc, bs, 1e-6, 1e-6, 1e-6, 2.0, 20, pm)
        for _ in range(10): f()
        g = torch.cuda.CUDAGraph(); s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            f()
            with torch.cuda.graph(g):
                for _ in range(50): f()
        torch.cuda.current_stream().wait_stream(s)
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True); g.replay(); torch.cuda.synchronize(); e0.record()
        for _ in range(10): g.replay()
        e1.record(); torch.cuda.synchronize()
        res['T%d %s' % (T, m or 'prod')] = round(e0.elapsed_time(e1) * 1000 / 500, 2)
print(json.dumps(res, indent=1)); json.dump(res, open(out, 'w'))
