"""Probe the accumulation order of the production lm_head GEMM: F.linear(x_bf16[M,4096], W_bf16[32320,4096]) -> BF16.
One GPU, light duty (a few dozen 1-ms GEMMs). Writes $ARM_OUT/kp-lmhead-order.npz + kp-lmhead-order.json + verdict.json.
(1) kernel names (torch.profiler) for F.linear BF16-out at M=1,2,4,8 and torch.mm FP32-out at M=4;
(2) random dumps: seeded x (several scales/M) against one seeded W; BF16 F.linear output and FP32 mm output saved
    (x and W saved too, so the CPU solver needs no regeneration);
(3) cancellation probes: x = ones, column n of W^T holds +2^24 at p_n, -2^24 at q_n, 1 at r_n, 0 elsewhere. The output is
    1 or 0 (or other small values) depending on which partial/sequence position each of p,q,r gets: one probe per column,
    32320 probes per GEMM; several probe sets and M values."""
import json, os, sys
import numpy as np
RUNTIME = '/opt/deepseek-v41/splitk/runtime'
N, K = 32320, 4096


def main():
    sys.path.insert(0, RUNTIME); os.chdir(RUNTIME)
    import torch
    import torch.nn.functional as F
    torch.cuda.set_device(0); dev = torch.device('cuda', 0)
    arm = os.environ.get('ARM_OUT', '.')
    report = dict(kernels={})
    g = torch.Generator().manual_seed(23)
    W = (torch.randn((N, K), generator=g) * 0.02).to(torch.bfloat16)
    Wd = W.to(dev)
    dump = dict(W=W.view(torch.int16).numpy())

    from torch.profiler import profile, ProfilerActivity
    for m in (1, 2, 4, 8):
        x = torch.randn((m, K), generator=g).to(torch.bfloat16).to(dev)
        for name, fn in (('linear_bf16', lambda: F.linear(x, Wd)), ('mm_fp32', lambda: torch.mm(x, Wd.t(), out_dtype=torch.float32))):
            if name == 'mm_fp32' and m != 4:
                continue
            fn(); torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                fn(); torch.cuda.synchronize()
            names = sorted({e.name for e in prof.events() if e.device_type.name == 'CUDA'})
            report['kernels']['%s_m%d' % (name, m)] = names
            print(name, m, names, flush=True)

    for m in (1, 4, 8):
        for trial, sx in enumerate((1.0, 30.0)):
            x = (torch.randn((m, K), generator=g) * sx).to(torch.bfloat16)
            xd = x.to(dev)
            lin = F.linear(xd, Wd).cpu(); ref = torch.mm(xd, Wd.t(), out_dtype=torch.float32).cpu()
            tag = 'm%d_t%d' % (m, trial)
            dump['x_' + tag] = x.view(torch.int16).numpy(); dump['lin_' + tag] = lin.view(torch.int16).numpy()
            dump['ref_' + tag] = ref.numpy()
            report.setdefault('random', {})[tag] = int((lin.view(torch.int16) != ref.to(torch.bfloat16).view(torch.int16)).sum())
    del Wd

    rng = np.random.default_rng(5)
    cols = np.arange(N)
    for s in range(6):
        # set 0..1: fully random p,q,r; set 2..3: p,q in same 16-chunk residue class mod 48 region, r random; 4..5: r near p
        p = rng.integers(0, K, N); q = rng.integers(0, K, N); r = rng.integers(0, K, N)
        if s in (2, 3):
            q = (p + 48 * rng.integers(1, 20, N)) % K
        if s in (4, 5):
            r = (p + rng.integers(-40, 41, N)) % K
        bad = (p == q) | (p == r) | (q == r)
        r[bad] = (p[bad] + 1 + (q[bad] == (p[bad] + 1) % K)) % K
        q[p == q] = (p[p == q] + 2) % K
        assert not ((p == q) | (p == r) | (q == r)).any()
        Wp = torch.zeros((N, K), dtype=torch.bfloat16)
        Wp[cols, p] = 2.0 ** 24; Wp[cols, q] = -(2.0 ** 24); Wp[cols, r] = 1.0
        Wpd = Wp.to(dev)
        dump['probe%d_pqr' % s] = np.stack([p, q, r]).astype(np.int32)
        for m in (1, 4, 8):
            xd = torch.ones((m, K), dtype=torch.bfloat16, device=dev)
            lin = F.linear(xd, Wpd).float().cpu().numpy()
            assert (lin == lin[:1]).all(), 'rows differ'
            dump['probe%d_m%d' % (s, m)] = lin[0]
            vals, counts = np.unique(lin[0], return_counts=True)
            report.setdefault('probes', {})['%d_m%d' % (s, m)] = {str(v): int(c) for v, c in zip(vals, counts)}
        ref = torch.mm(torch.ones((4, K), dtype=torch.bfloat16, device=dev), Wpd.t(), out_dtype=torch.float32).cpu().numpy()
        dump['probe%d_mmfp32' % s] = ref[0]
        print('probe', s, report['probes']['%d_m4' % s], flush=True)
        del Wpd
    np.savez(os.path.join(arm, 'kp-lmhead-order.npz'), **dump)
    json.dump(report, open(os.path.join(arm, 'kp-lmhead-order.json'), 'w'), indent=1)
    json.dump(dict(p2p_gather=True, _run_id=os.environ.get('DSV4_RUN_ID'), _revision=os.environ.get('DSV4_EXPERIMENT_REVISION')),
              open(os.path.join(arm, 'verdict.json'), 'w'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
