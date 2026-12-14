"""Single-GPU test of the async NVMe Engram handshake (k23 eng_signal/eng_wait + host worker) vs the pinned backend kernel.
Eager and CUDA-graph replays with fresh ids each replay. usage: test_engram_async_gpu.py OUT.json (PREBOOT_KERNEL_DRIVER)"""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kp_v41_engram_async as A
import test_engram_async_cpu as C
LIB = os.environ.get('ENGRAM_ASYNC_LIB', '/opt/deepseek-v41/kernels/kp_v41/iq2port/kern/build/k23/kp_iq_k23.so')
torch.ops.load_library(LIB)
dev = torch.device('cuda')
off, nrows = C.tensor()
M = 200000                                   # reference vocab window [lo, lo+M) pinned in full
lo, lb = 5_000_000, 0
hi = lo + M
th, lh, hs = 24, 6, 6
res = {'lib': LIB, 'cases': 0, 'fail': []}
ref_tab = torch.empty(M, A.RB, dtype=torch.uint8).pin_memory()
with open(C.GGUF, 'rb', buffering=0) as f:
    f.seek(off + (lb + lo) * A.RB); f.readinto(memoryview(ref_tab.numpy()).cast('B'))
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor as uva
ref_dev = uva(ref_tab)
t = A.Table(C.GGUF, off, lb, lo, hi, hs, lh, th, dev, 4096, 262144, ThreadPoolExecutor(8))


def ids_for(T, g):
    x = torch.randint(lo - 1000, hi + 1000, (T, th), generator=g, dtype=torch.int64).to(torch.int32)
    x[torch.rand((T, th), generator=g) < 0.1] = -1
    return x.to(dev)


def run_async(ids, out):
    T = ids.shape[0]
    t.H[:T, :lh].copy_(ids[:, hs:hs + lh], non_blocking=True)
    torch.ops.kp_iq.eng_signal(t.seq, t.F_dev, T)
    torch.ops.kp_iq.eng_wait(t.seq, t.F_dev, t.budget, t.err)
    torch.ops.kp_iq.engram_iq4(t.R_dev[:T], t.C_dev, out, 0, t.cap, hs, lh, th)


def run_ref(ids, out):
    torch.ops.kp_iq.engram_iq4(ids, ref_dev, out, lo, hi, hs, lh, th)


g = torch.Generator().manual_seed(0)
for T in (1, 4, 8, 16, 256, 2048):                       # eager
    ids = ids_for(T, g)
    a = torch.zeros(T, lh, 256, dtype=torch.bfloat16, device=dev); b = torch.zeros_like(a)
    run_async(ids, a); run_ref(ids, b); torch.cuda.synchronize()
    ok = torch.equal(a.view(torch.int16), b.view(torch.int16)) and int(t.err.item()) == 0
    res['cases'] += 1
    if not ok: res['fail'].append(('eager', T))
for T in (4, 8, 16):                                       # graph capture, replays with new ids in the same static buffer
    ids_static = ids_for(T, g); out = torch.zeros(T, lh, 256, dtype=torch.bfloat16, device=dev)
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        run_async(ids_static, out)
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        run_async(ids_static, out)
    tl = []
    for rep in range(50):
        ids_static.copy_(ids_for(T, g))
        t0 = time.time(); gr.replay(); torch.cuda.synchronize(); tl.append((time.time() - t0) * 1e3)
        ref = torch.zeros_like(out); run_ref(ids_static, ref); torch.cuda.synchronize()
        res['cases'] += 1
        if not (torch.equal(out.view(torch.int16), ref.view(torch.int16)) and int(t.err.item()) == 0):
            res['fail'].append(('graph', T, rep))
    res['graph_ms_T%d' % T] = round(float(np.median(tl)), 3)
t.stop = True
res['worker'] = t.stats
res['result'] = 'PASS' if not res['fail'] else 'FAIL'
json.dump(res, open(sys.argv[1], 'w'), indent=1, default=str); print(json.dumps(res, default=str))
sys.exit(0 if res['result'] == 'PASS' else 1)
