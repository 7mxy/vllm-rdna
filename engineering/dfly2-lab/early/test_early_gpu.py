"""One-GPU check of kp_early pick/copy against a torch reference. usage: test_early_gpu.py [OUT.json]  (EARLY_LIB env)"""
import json, sys, torch
import os
LIB = os.environ.get('EARLY_LIB', '/opt/deepseek-v41/kernels/kp_v41/early/build/e2/kp_early_e2.so')
OUTP = sys.argv[1] if len(sys.argv) > 1 else None
torch.ops.load_library(LIB)
dev = 'cuda'; torch.manual_seed(0)
res = {'cases': []}; ok_all = True
E, K, nloc, topk, R = 384, 5120, 96, 6, 2
for case, (T, wdt) in enumerate([(4, torch.bfloat16), (8, torch.float32), (16, torch.bfloat16), (1, torch.float32)]):
    x = torch.randn(T, K, device=dev, dtype=torch.bfloat16)
    w = (torch.randn(E, K, device=dev) * 0.02).to(wdt)
    bias = (torch.randn(E, device=dev) * 0.1).float()
    gmap = torch.full((E,), -1, dtype=torch.int32, device=dev)
    loc = torch.randperm(E, device=dev)[:nloc]; gmap[loc] = torch.arange(nloc, dtype=torch.int32, device=dev)
    emap = torch.arange(nloc, dtype=torch.int32, device=dev); cold = torch.rand(nloc, device=dev) < 0.5
    emap[cold] = -1 - torch.arange(int(cold.sum()), dtype=torch.int32, device=dev)
    emap0 = emap.clone()
    logits = torch.zeros(16, E, device=dev); counter = torch.zeros(2, dtype=torch.int32, device=dev)
    plan = torch.full((4 * R,), -1, dtype=torch.int32, device=dev); plan[3::4] = 0
    pad = torch.zeros(T, dtype=torch.bool, device=dev)
    base = 47
    torch.ops.kp_early.pick(x, w, bias, emap, gmap, pad, logits, counter[:1], plan, base, R, topk, 1)
    # reference
    lg = x.float() @ w.float().t()
    sc = torch.sqrt(torch.nn.functional.softplus(lg)) + bias
    ids = sc.topk(topk, dim=1).indices
    cnt = torch.zeros(nloc, dtype=torch.int64, device=dev)
    for g in ids.flatten().tolist():
        le = int(gmap[g])
        if le >= 0 and int(emap0[le]) < 0: cnt[le] += 1
    exp = []
    c = cnt.clone()
    for r in range(R):
        if int(c.max()) <= 0: break
        be = int(torch.argmax(c)); exp.append(be); c[be] = 0
    got = [int(plan[4 * r]) for r in range(R) if int(plan[4 * r + 3])]
    lmax = (logits[:T] - lg).abs().max().item()
    # copy: hot [H, rows, rb], cold [Nc, rows, rb]
    H, Nc = 49, int(cold.sum())
    h = [torch.randint(0, 255, (H, 64, 1480), dtype=torch.uint8, device=dev) for _ in range(2)] + [torch.randint(0, 255, (H, 128, 666), dtype=torch.uint8, device=dev)]
    cpin = [torch.randint(0, 255, (Nc, 64, 1480), dtype=torch.uint8).pin_memory() for _ in range(2)] + [torch.randint(0, 255, (Nc, 128, 666), dtype=torch.uint8).pin_memory()]
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
    cv = [get_accelerator_view_from_cpu_tensor(c_) for c_ in cpin]
    plan_copy = plan.clone()
    torch.ops.kp_early.copy(plan, R, 8, h[0], h[1], h[2], cv[0], cv[1], cv[2], emap, counter[1:])
    torch.cuda.synchronize()
    copy_ok = True; pub_ok = True
    for r in range(R):
        if not int(plan[4 * r + 3]): continue
        le, old, slot = int(plan[4 * r]), int(plan[4 * r + 1]), int(plan[4 * r + 2])
        for m in range(3):
            copy_ok &= bool(torch.equal(h[m][slot].cpu(), cpin[m][-1 - old]))
        pub_ok &= int(emap[le]) == slot
    # second pick restores emap
    torch.ops.kp_early.pick(x, w, bias, emap, gmap, pad, logits, counter[:1], plan, base, R, topk, 1)
    torch.cuda.synchronize()
    restore_ok = bool(torch.equal(emap, emap0))
    ok = (got == exp) and copy_ok and pub_ok and restore_ok and int(counter[0]) == 0 and int(counter[1]) == 0
    ok_all &= ok
    res['cases'].append(dict(T=T, w=str(wdt), plan=got, expect=exp, logit_maxdiff=lmax, copy=copy_ok, publish=pub_ok, restore=restore_ok, ok=ok))
    print(res['cases'][-1], flush=True)
res['ok'] = ok_all
print('EARLY_GPU_TEST', 'PASS' if ok_all else 'FAIL', flush=True)
if OUTP: json.dump(res, open(OUTP, 'w'), indent=1)
sys.exit(0 if ok_all else 1)
