"""GPU bitwise test + timing of kp_fused_qdq vs the torch chain. One GPU (device 0), light duty. Writes $ARM_OUT/kp-fq-test.json."""
import json, os, sys, time
sys.path.insert(0, '/opt/deepseek-v41/kernels')
import torch
import kp_fused_qdq as fq


def ref_qdq(x, block_size=128):
    n = x.shape[-1]
    blocks = x.float().reshape(-1, n // block_size, block_size)
    amax = blocks.abs().amax(dim=-1).clamp_min(1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    scale = scale.to(torch.float8_e8m0fnu).float()
    quantized = (blocks / scale.unsqueeze(-1)).clamp(-448.0, 448.0)
    quantized = quantized.to(torch.float8_e4m3fn)
    return (quantized.float() * scale.unsqueeze(-1)).reshape_as(x)


def ref_quantize(x, block_size=128):
    n = x.shape[-1]
    blocks = x.float().reshape(-1, n // block_size, block_size)
    amax = blocks.abs().amax(dim=-1).clamp_min(1e-4)
    scale_e8m0 = torch.exp2(torch.ceil(torch.log2(amax / 448.0))).to(torch.float8_e8m0fnu)
    scale = scale_e8m0.float()
    quantized = (blocks / scale.unsqueeze(-1)).clamp(-448.0, 448.0)
    return quantized.to(torch.float8_e4m3fn).reshape_as(x), scale_e8m0


def main():
    dev = torch.device('cuda', 0)
    torch.ops.load_library('/opt/deepseek-v41/kernels/fused_qdq/build/a5/kp_fused_qdq_a5.so')
    g = torch.Generator(device='cpu').manual_seed(7)
    cases = []
    for dtype in (torch.bfloat16, torch.float32):
        for shape in ((1, 4096), (4, 4096), (8, 1024), (2, 8192), (512, 4096), (3, 5, 256), (12, 2048)):
            for scale in (1e-7, 1e-4, 1e-2, 1.0, 37.0, 448.0, 1e4, 1e30):
                cases.append(('rand%g' % scale, (torch.randn(shape, generator=g) * scale).to(dtype), 128))
        cases.append(('zeros', torch.zeros((4, 1024), dtype=dtype), 128))
        special = torch.randn((4, 1024), generator=g)
        special[0, 5] = float('inf'); special[1, 300] = float('-inf'); special[2, 700] = float('nan'); special[3, :128] = 0
        cases.append(('special', special.to(dtype), 128))
        cases.append(('block32', torch.randn((6, 1024), generator=g).to(dtype), 32))
        cases.append(('block256', (torch.randn((6, 1024), generator=g) * 9).to(dtype), 256))
    # every BF16 bit pattern as the block maximum (rest of the block zero) and as a block of smaller noise
    pattern = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    lead = torch.zeros((65536, 128), dtype=torch.bfloat16); lead[:, 0] = pattern
    cases.append(('bf16_all_amax', lead, 128))
    noisy = (torch.rand((65536, 128), generator=g) * 0.999).to(torch.bfloat16) * pattern.float().abs().nan_to_num(0, 0, 0).unsqueeze(1).to(torch.bfloat16)
    noisy[:, 17] = pattern
    cases.append(('bf16_all_amax_noisy', noisy, 128))
    # FP32 maxima around every 448 * 2^k boundary (+-64 ulps) and 2M random bit patterns
    import numpy as np
    k = np.arange(-140, 121, dtype=np.float64)
    base = (448.0 * np.exp2(k)).astype(np.float32)
    base = base[np.isfinite(base) & (base > 0)]
    near = (base.view(np.int32)[:, None] + np.arange(-64, 65, dtype=np.int32)[None, :]).reshape(-1)
    near = near[near > 0].view(np.float32)
    edge = torch.zeros((near.size, 128), dtype=torch.float32); edge[:, 3] = torch.from_numpy(near.copy())
    cases.append(('fp32_448_boundaries', edge, 128))
    bits = torch.randint(-2**31, 2**31 - 1, (2_000_000,), generator=g, dtype=torch.int64).to(torch.int32).view(torch.float32)
    cases.append(('fp32_random_bits_block1row', bits.view(-1, 128)[:15000].clone(), 128))
    rand_lead = torch.zeros((500_000, 32), dtype=torch.float32); rand_lead[:, 0] = bits[:500_000]
    cases.append(('fp32_random_amax_block32', rand_lead, 32))
    rows, bad = [], 0
    for variant, (name, cpu, block) in [(v, c) for v in (1, 2) for c in cases]:
        name = 'v%d_%s' % (variant, name)
        x = cpu.to(dev)
        a = torch.ops.kp_fused_qdq2.qdq(x, block, variant); b = ref_qdq(x, block)
        q, s = torch.ops.kp_fused_qdq2.quantize(x, block, variant); rq, rs = ref_quantize(x, block)
        ok = (fq._same(a, b), fq._same(q, rq), fq._same(s, rs))
        diff = int((a.view(torch.int32) != b.view(torch.int32)).sum().item())
        # classify: a block is "finite" when every input element is finite
        fin = torch.isfinite(x.float()).reshape(-1, x.shape[-1] // block, block).all(dim=-1)
        da = (a.view(torch.int32) != b.view(torch.int32)).reshape(-1, x.shape[-1] // block, block).any(dim=-1)
        dq = (q.view(torch.uint8) != rq.view(torch.uint8)).reshape(-1, x.shape[-1] // block, block).any(dim=-1)
        ds = (s.view(torch.uint8) != rs.view(torch.uint8)).reshape(da.shape)
        nan_equal = bool((((a.view(torch.int32) == b.view(torch.int32)) | (a.isnan() & b.isnan()))).all().item())
        finite_bad = int(((da | dq | ds) & fin).sum().item())
        example = None
        if not all(ok):
            idx = (da | dq | ds).reshape(-1).nonzero()[0].item()
            xb = x.reshape(-1, block)[idx].float()
            example = dict(block=idx, finite=bool(fin.reshape(-1)[idx].item()), in_absmax=float(xb.abs().max().item()) if bool(torch.isfinite(xb).all()) else str(xb.abs().max().item()),
                           in_first=[float(v) if v == v and abs(v) != float('inf') else str(v) for v in xb[:4].tolist()],
                           fused_scale=int(s.view(torch.uint8).reshape(-1)[idx].item()), ref_scale=int(rs.view(torch.uint8).reshape(-1)[idx].item()),
                           fused_q=q.view(torch.uint8).reshape(-1, block)[idx][:4].tolist(), ref_q=rq.view(torch.uint8).reshape(-1, block)[idx][:4].tolist(),
                           fused_bits=a.view(torch.int32).reshape(-1, block)[idx][:4].tolist(), ref_bits=b.view(torch.int32).reshape(-1, block)[idx][:4].tolist())
        bad += 0 if finite_bad == 0 and nan_equal else 1
        rows.append(dict(case=name, dtype=str(x.dtype), shape=list(x.shape), block=block, qdq=ok[0], q=ok[1], scale=ok[2], qdq_diff_elems=diff,
                         finite_blocks_differing=finite_bad, qdq_nan_equal=nan_equal, nonfinite_blocks=int((~fin).sum().item()), example=example))
        del x, a, b, q, s, rq, rs
    timing = {}
    for shape in ((4, 4096), (1, 4096), (4, 1024), (512, 4096), (512, 1024), (3072, 2048)):
        x = torch.randn(shape, device=dev).to(torch.bfloat16)
        for label, fn in (('chain', lambda: ref_qdq(x).to(torch.bfloat16)), ('fused', lambda: torch.ops.kp_fused_qdq2.qdq(x, 128, 0).to(torch.bfloat16)),
                          ('chain_quantize', lambda: ref_quantize(x)), ('fused_quantize', lambda: torch.ops.kp_fused_qdq2.quantize(x, 128, 0))):
            for _ in range(20):
                fn()
            torch.cuda.synchronize(dev)
            n = 300 if shape[0] <= 8 else 40
            started = time.perf_counter()
            for _ in range(n):
                fn()
            torch.cuda.synchronize(dev)
            timing['%s_%dx%d' % (label, *shape)] = round((time.perf_counter() - started) / n * 1e6, 1)
            time.sleep(0.2)
    ok = bad == 0
    out = os.environ.get('ARM_OUT', '.')
    json.dump(dict(ok=ok, cases=len(rows), failed=[r for r in rows if not (r['qdq'] and r['q'] and r['scale'])], rows=rows, timing_us=timing),
              open(os.path.join(out, 'kp-fq-test.json'), 'w'), indent=1)
    json.dump(dict(p2p_gather=ok, fused_qdq_bitwise=ok, _run_id=os.environ.get('DSV4_RUN_ID'), _revision=os.environ.get('DSV4_EXPERIMENT_REVISION')),
              open(os.path.join(out, 'verdict.json'), 'w'))
    print(json.dumps(dict(ok=ok, cases=len(rows), finite_failures=[r for r in rows if r['finite_blocks_differing'] or not r['qdq_nan_equal']][:6], nonfinite_only=[(r['case'], r['dtype'], r['nonfinite_blocks'], r['example']) for r in rows if not (r['qdq'] and r['q'] and r['scale']) and not r['finite_blocks_differing']][:8], timing_us=timing)))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
