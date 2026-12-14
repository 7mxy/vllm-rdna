"""Second structure probe for torch.mm(x_bf16, W_bf16.T, out_dtype=float32): columns beyond 127 and other row counts.
Same trick as kp_mm_probe.py (one 2^27 term among ones). Writes $ARM_OUT/kp-mm-probe2.npz and verdict.json."""
import json, os, sys
import numpy as np
RUNTIME = '/opt/deepseek-v41/splitk/runtime'


def main():
    sys.path.insert(0, RUNTIME); os.chdir(RUNTIME)
    import torch
    torch.cuda.set_device(0); dev = torch.device('cuda', 0)
    big = float(2 ** 27); out = {}
    for n, cols in ((512, (0, 64, 127, 128, 129, 191, 192, 255, 256, 384, 511)), (160, (0, 127, 128, 159)), (2048, (0, 128, 1024, 2047)),
                    (1024, (0, 128, 1023))):
        w = torch.ones((n, 4096), dtype=torch.bfloat16, device=dev)
        res_all = np.zeros((len(cols), 4096), dtype=np.float32)
        for start in range(0, 4096, 4):
            x = torch.ones((4, 4096), dtype=torch.bfloat16)
            for r in range(4):
                x[r, start + r] = big
            res = torch.mm(x.to(dev), w.T, out_dtype=torch.float32)[:, list(cols)].cpu().numpy()
            res_all[:, start:start + 4] = res.T
        out['probe_n%d' % n] = res_all; out['cols_n%d' % n] = np.array(cols)
    w = torch.ones((64, 4096), dtype=torch.bfloat16, device=dev)
    for m in (1, 8, 12, 16):
        res_all = np.zeros(4096, dtype=np.float32)
        for start in range(0, 4096, m):
            x = torch.ones((m, 4096), dtype=torch.bfloat16)
            for r in range(m):
                x[r, start + r] = big
            res_all[start:start + m] = torch.mm(x.to(dev), w.T, out_dtype=torch.float32)[:, 0].cpu().numpy()
        out['probe_m%d' % m] = res_all
    # determinism: same call 20 times, random data, N=512
    g = torch.Generator().manual_seed(9)
    x = torch.randn((4, 4096), generator=g).to(torch.bfloat16).to(dev); w = (torch.randn((512, 4096), generator=g) * 0.05).to(torch.bfloat16).to(dev)
    first = torch.mm(x, w.T, out_dtype=torch.float32)
    out['repeat_identical'] = np.array([all(bool(torch.equal(first, torch.mm(x, w.T, out_dtype=torch.float32))) for _ in range(20))])
    out['x_r'] = x.float().cpu().numpy(); out['w_r'] = w.float().cpu().numpy(); out['ref_r'] = first.cpu().numpy()
    arm = os.environ.get('ARM_OUT', '.')
    np.savez(os.path.join(arm, 'kp-mm-probe2.npz'), **out)
    json.dump(dict(p2p_gather=True, _run_id=os.environ.get('DSV4_RUN_ID'), _revision=os.environ.get('DSV4_EXPERIMENT_REVISION')),
              open(os.path.join(arm, 'verdict.json'), 'w'))
    print('PROBE2 repeat_identical', out['repeat_identical'].tolist(), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
