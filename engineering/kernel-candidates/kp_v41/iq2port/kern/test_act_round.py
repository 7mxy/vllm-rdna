"""Single-GPU check: kp_iq.moe_act_round == moe_act + kp_v41_iq_qdq.round_blocks, bitwise, incl. NaN/Inf blocks, limit on/off,
plus latency. Usage: test_act_round.py <out.json> [lib]"""
import json, sys, time, os
import torch
out = sys.argv[1]
lib = sys.argv[2] if len(sys.argv) > 2 else '/opt/deepseek-v41/kernels/kp_v41/iq2port/kern/build/k25/kp_iq_k25.so'
torch.ops.load_library(lib)
sys.path.insert(0, '/opt/deepseek-v41/kernels/kp_v41')
from kp_v41_iq_qdq import round_blocks
ops = torch.ops.kp_iq
torch.manual_seed(20261204)
res = dict(library=lib, cases=0, bad=[], latency_us=[])

for I in (1536, 2304, 5120, 128):
    for rows in (1, 7, 16, 48, 256):
        for lim, has in ((0.0, 0), (7.0, 1), (0.5, 1)):
            for scale in (1.0, 1e-4, 1e4):
                gs = (torch.randn(rows, I, device='cuda') * scale)
                us = (torch.randn(rows, I, device='cuda') * scale)
                w = torch.rand(rows, device='cuda')
                if scale == 1e4:      # force inf/nan blocks and exact-half cases
                    gs.view(-1)[::997] = float('inf'); us.view(-1)[::1013] = float('nan')
                    gs.view(-1)[1::512] = 0.0
                ref = round_blocks(ops.moe_act(gs, us, w, lim, has))
                got = ops.moe_act_round(gs, us, w, lim, has)
                ok = torch.equal(ref.view(torch.int16), got.view(torch.int16))
                res['cases'] += 1
                if not ok:
                    n = int((ref.view(torch.int16) != got.view(torch.int16)).sum())
                    res['bad'].append(dict(I=I, rows=rows, limit=lim, has=has, scale=scale, mismatched=n))

def bench(fn, n=200):
    for _ in range(10):
        fn()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) * 1e6 / n

for rows, I in ((16, 1536), (16, 5120), (128, 1536)):
    gs = torch.randn(rows, I, device='cuda'); us = torch.randn(rows, I, device='cuda'); w = torch.rand(rows, device='cuda')
    res['latency_us'].append(dict(rows=rows, I=I, old=bench(lambda: round_blocks(ops.moe_act(gs, us, w, 0.0, 0))),
                                  new=bench(lambda: ops.moe_act_round(gs, us, w, 0.0, 0))))
res['pass'] = not res['bad']
json.dump(res, open(out, 'w'), indent=1)
print(json.dumps(res)[:1200], flush=True)
sys.exit(0 if res['pass'] else 1)
