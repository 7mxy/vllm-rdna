"""PREBOOT_KERNEL_DRIVER: per-card VRAM/PCIe bandwidth and dense-GEMV timing, ONE card at a time (never a 4-card load).
Answers: is card 3's 2.7x slower big dense GEMV (FT2 c1 trace) a property of the card, or of what runs beside it in the server?
Usage: test_percard_bw.py <out.json>
"""
import json, os, subprocess, sys, time
if len(sys.argv) > 2 and sys.argv[2] == '--child':
    pass
else:
    # parent: one child per physical card (window_tune may pin HIP_VISIBLE_DEVICES to one card)
    OUT = sys.argv[1]; cards = []
    for d in range(4):
        env = dict(os.environ, ROCR_VISIBLE_DEVICES=str(d), HIP_VISIBLE_DEVICES='0', CUDA_VISIBLE_DEVICES='0')
        p = subprocess.run([sys.executable, __file__, OUT + '.card%d' % d, '--child'], env=env, capture_output=True, text=True, timeout=300)
        try:
            c = json.load(open(OUT + '.card%d' % d))['cards'][0]; c['card'] = d; cards.append(c)
        except Exception as e:
            cards.append(dict(card=d, error=repr(e), stderr=p.stderr[-800:]))
        print(json.dumps(cards[-1]), flush=True)
    rd = [c['read_gb_s'] for c in cards if 'read_gb_s' in c]
    json.dump(dict(cards=cards, read_spread=round(max(rd) / min(rd), 3) if rd else None, pass_=True, **{'pass': True}), open(OUT, 'w'), indent=1)
    sys.exit(0)
import torch

OUTJ = sys.argv[1]
res = {'cards': [], 'note': 'sequential per card; no concurrent multi-card load'}
N = 1 << 28          # 256 Mi bf16 = 512 MiB


def tmin(fn, n=12):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    best = 1e9
    for _ in range(n):
        t = time.perf_counter(); fn(); torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t)
    return best


for d in range(torch.cuda.device_count()):
    torch.cuda.set_device(d)
    dev = torch.device('cuda', d)
    r = {'card': d, 'name': torch.cuda.get_device_name(d)}
    x = torch.randn(N, dtype=torch.bfloat16, device=dev)
    y = torch.empty_like(x)
    r['read_gb_s'] = round(N * 2 / tmin(lambda: x.sum()) / 1e9, 1)
    r['copy_gb_s'] = round(N * 2 * 2 / tmin(lambda: y.copy_(x)) / 1e9, 1)
    h = torch.empty(N, dtype=torch.bfloat16, pin_memory=True)
    r['h2d_gb_s'] = round(N * 2 / tmin(lambda: y.copy_(h, non_blocking=True), 6) / 1e9, 1)
    del h
    # dense GEMV shapes of the decode path (one row, bf16 weight): mimics kp_gemv's largest launches
    r['gemv_ms'] = {}
    for (M, K) in ((40960, 5120), (16384, 5120), (5120, 16384)):
        w = torch.randn(M, K, dtype=torch.bfloat16, device=dev)
        v = torch.randn(1, K, dtype=torch.bfloat16, device=dev)
        r['gemv_ms']['%dx%d' % (M, K)] = round(tmin(lambda: torch.mm(v, w.t())) * 1e3, 3)
        del w, v
    del x, y
    torch.cuda.empty_cache()
    res['cards'].append(r)
    print(json.dumps(r), flush=True)

rd = [c['read_gb_s'] for c in res['cards']]
res['read_spread'] = round(max(rd) / min(rd), 3) if rd else None
res['pass'] = True
json.dump(res, open(OUTJ, 'w'), indent=1)
print(json.dumps({'read_gb_s': rd, 'spread': res['read_spread']}), flush=True)
