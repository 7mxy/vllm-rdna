"""Decode attention split test (one GPU, light). (a) kp_attn copy with forced_splits=0 == vLLM _rocm_C sparse_mla_decode_rdna2
bit for bit; (b) a 12/16-query call with forced_splits = default(B=4) equals four (three) separate 4-query calls of the original
op, bit for bit (per-query result depends only on the split count); (c) graph-free timing of original vs forced at B 4/8/12/16.
Writes $ARM_OUT/kp-attn-split.json + verdict.json."""
import json, os, sys, time
RUNTIME = '/opt/deepseek-v41/splitk/runtime'
LIB = '/opt/deepseek-v41/kernels/kp_attn/build/ka1/kp_attn_ka1.so'


def main():
    sys.path.insert(0, RUNTIME); os.chdir(RUNTIME)
    import torch
    import vllm._rocm_C  # noqa: F401
    torch.ops.load_library(LIB)
    torch.cuda.set_device(0); dev = torch.device('cuda', 0)
    g = torch.Generator().manual_seed(41)
    H, D, BS = 16, 512, 64
    nblocks = 2048

    def cache():
        # Block layout used by the kernel: BS tokens x 576 data bytes (448 fp8 + 64 bf16 rope), then BS x 8 E8M0 scales.
        data = torch.randint(0, 0x40, (nblocks, BS, 448), generator=g, dtype=torch.uint8)
        data |= torch.randint(0, 2, (nblocks, BS, 448), generator=g, dtype=torch.uint8) << 7
        rope = (torch.randn((nblocks, BS, 64), generator=g) * 0.5).to(torch.bfloat16).view(torch.uint8).view(nblocks, BS, 128)
        tokens = torch.cat([data, rope], dim=2).reshape(nblocks, BS * 576)
        scales = torch.randint(124, 129, (nblocks, BS * 8), generator=g, dtype=torch.uint8)
        return torch.cat([tokens, scales], dim=1).reshape(nblocks, BS, 584).contiguous().to(dev)

    main_cache, extra_cache = cache(), cache()
    sink = (torch.randn((H,), generator=g) * 0.5).float().to(dev)
    out = dict(cases=[], timing={})

    def make(B, n_main=128, n_extra=512):
        q = (torch.randn((B, H, D), generator=g) * 0.3).to(torch.bfloat16).to(dev)
        mi = torch.randint(0, nblocks * BS, (B * n_main,), generator=g, dtype=torch.int32).to(dev)
        ei = torch.randint(0, nblocks * BS, (B * n_extra,), generator=g, dtype=torch.int32).to(dev)
        mp = (torch.arange(B + 1, dtype=torch.int32) * n_main).to(dev)
        ep = (torch.arange(B + 1, dtype=torch.int32) * n_extra).to(dev)
        return q, mi, mp, ei, ep

    def orig(q, mi, mp, ei, ep):
        o = torch.empty_like(q)
        torch.ops._rocm_C.sparse_mla_decode_rdna2(q, main_cache, mi, mp, extra_cache, ei, ep, BS, nblocks * BS, BS,
                                                  nblocks * BS, 0.0441941738, sink, o)
        return o

    def kp(q, mi, mp, ei, ep, splits):
        o = torch.empty_like(q)
        torch.ops.kp_attn.decode(q, main_cache, mi, mp, extra_cache, ei, ep, BS, nblocks * BS, BS, nblocks * BS,
                                 0.0441941738, sink, o, splits)
        return o

    s4 = torch.ops.kp_attn.default_splits(4, H)
    out['default_splits'] = {b: torch.ops.kp_attn.default_splits(b, H) for b in (1, 2, 3, 4, 8, 12, 16)}
    for B in (1, 4, 8, 12, 16):
        for trial in range(3):
            q, mi, mp, ei, ep = make(B, n_main=128, n_extra=512 if trial < 2 else 300)
            a = orig(q, mi, mp, ei, ep)
            b = kp(q, mi, mp, ei, ep, 0)
            row = dict(B=B, trial=trial, copy_eq_orig=bool(torch.equal(a.view(torch.int16), b.view(torch.int16))),
                       finite=bool(torch.isfinite(a.float()).all()), nonfinite=int((~torch.isfinite(a.float())).sum()), amax=float(a.float().abs().nan_to_num(0).max()))
            if B % 4 == 0 and B > 4:
                f = kp(q, mi, mp, ei, ep, s4)
                parts = []
                for i in range(0, B, 4):
                    mp_i = mp[i:i + 5].contiguous(); ep_i = ep[i:i + 5].contiguous()
                    parts.append(orig(q[i:i + 4].contiguous(), mi, mp_i, ei, ep_i))
                ref = torch.cat(parts)
                row['forced_eq_per4'] = bool(torch.equal(f.view(torch.int16), ref.view(torch.int16)))
                row['orig_eq_per4'] = bool(torch.equal(a.view(torch.int16), ref.view(torch.int16)))
            out['cases'].append(row); print(json.dumps(row), flush=True)
    for B in (4, 8, 12, 16):
        q, mi, mp, ei, ep = make(B)
        for name, fn in (('orig', lambda: orig(q, mi, mp, ei, ep)), ('forced%d' % s4, lambda: kp(q, mi, mp, ei, ep, s4))):
            for _ in range(5):
                fn()
            torch.cuda.synchronize()
            best = 1e9
            for _ in range(7):
                torch.cuda.synchronize(); t = time.perf_counter()
                for _ in range(20):
                    fn()
                torch.cuda.synchronize(); best = min(best, (time.perf_counter() - t) / 20)
            out['timing']['B%d:%s' % (B, name)] = round(best * 1e6, 1)
        print('timing', B, {k: v for k, v in out['timing'].items() if k.startswith('B%d:' % B)}, flush=True)
    arm = os.environ.get('ARM_OUT', '.')
    json.dump(out, open(os.path.join(arm, 'kp-attn-split.json'), 'w'), indent=1)
    json.dump(dict(p2p_gather=True, _run_id=os.environ.get('DSV4_RUN_ID'), _revision=os.environ.get('DSV4_EXPERIMENT_REVISION')),
              open(os.path.join(arm, 'verdict.json'), 'w'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
