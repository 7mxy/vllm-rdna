"""Dump what is needed to identify the accumulation order of torch.mm(x_bf16, W_bf16.T, out_dtype=float32) (one GPU, light).
(a) random cases: x [4, 4096], W [N, 4096] for N in 64, 160, 512 and the BLAS result, plus the FP32-input result;
(b) structure probes: all terms are 1.0 except one term 2^27 at position j (FP32 ulp there is 16), so the result minus 2^27
    tells how many of the other terms were accumulated before being added to the big one. Done for every j in 0..4095 with
    the big value in x (and W = ones), with M = 4 rows per call as in production; and the same with the big value in W.
Writes $ARM_OUT/kp-mm-probe.npz and verdict.json."""
import json, os, sys
import numpy as np

RUNTIME = '/opt/deepseek-v41/splitk/runtime'


def main():
    sys.path.insert(0, RUNTIME); os.chdir(RUNTIME)
    import torch
    torch.cuda.set_device(0); dev = torch.device('cuda', 0)
    g = torch.Generator().manual_seed(5)
    out = {}
    for n in (64, 160, 512):
        x = (torch.randn((4, 4096), generator=g)).to(torch.bfloat16)
        w = (torch.randn((n, 4096), generator=g) * 0.05).to(torch.bfloat16)
        ref = torch.mm(x.to(dev), w.to(dev).T, out_dtype=torch.float32)
        ref32 = torch.mm(x.to(dev).float(), w.to(dev).float().T)
        out['x_%d' % n] = x.float().numpy(); out['w_%d' % n] = w.float().numpy()
        out['ref_%d' % n] = ref.cpu().numpy(); out['ref32_%d' % n] = ref32.cpu().numpy()
    big = float(2 ** 27)
    ones_w = torch.ones((64, 4096), dtype=torch.bfloat16, device=dev)
    probe_x = np.zeros(4096, dtype=np.float32)
    for start in range(0, 4096, 4):
        x = torch.ones((4, 4096), dtype=torch.bfloat16)
        for r in range(4):
            x[r, start + r] = big
        res = torch.mm(x.to(dev), ones_w.T, out_dtype=torch.float32)
        probe_x[start:start + 4] = res[:, 0].cpu().numpy()
        if start == 0:
            out['probe_x_cols_equal'] = np.array([bool((res == res[:, :1]).all().item())])
    out['probe_x'] = probe_x
    ones_x = torch.ones((4, 4096), dtype=torch.bfloat16, device=dev)
    probe_w = np.zeros(4096, dtype=np.float32)
    for start in range(0, 4096, 64):
        w = torch.ones((64, 4096), dtype=torch.bfloat16)
        for r in range(64):
            w[r, start + r] = big
        res = torch.mm(ones_x, w.to(dev).T, out_dtype=torch.float32)
        probe_w[start:start + 64] = res[0].cpu().numpy()
    out['probe_w'] = probe_w
    # second probe family: the big term is negative-cancelled at the end, exposing the order of the remaining terms
    x = torch.ones((4, 4096), dtype=torch.bfloat16); x[:, 0] = big; x[:, 4095] = -big
    out['probe_cancel_ends'] = torch.mm(x.to(dev), ones_w.T, out_dtype=torch.float32)[:, 0].cpu().numpy()
    x = torch.ones((4, 4096), dtype=torch.bfloat16); x[:, 0] = big; x[:, 1] = -big
    out['probe_cancel_adjacent'] = torch.mm(x.to(dev), ones_w.T, out_dtype=torch.float32)[:, 0].cpu().numpy()
    arm = os.environ.get('ARM_OUT', '.')
    np.savez(os.path.join(arm, 'kp-mm-probe.npz'), **out)
    json.dump(dict(p2p_gather=True, _run_id=os.environ.get('DSV4_RUN_ID'), _revision=os.environ.get('DSV4_EXPERIMENT_REVISION')),
              open(os.path.join(arm, 'verdict.json'), 'w'))
    vals, counts = np.unique(probe_x - big, return_counts=True)
    print('PROBE_X surviving-ones histogram', dict(zip(vals.tolist()[:12], counts.tolist()[:12])), flush=True)
    print('PROBE_X first 40', (probe_x[:40] - big).tolist(), flush=True)
    print('PROBE_CANCEL', out['probe_cancel_ends'].tolist(), out['probe_cancel_adjacent'].tolist(), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
