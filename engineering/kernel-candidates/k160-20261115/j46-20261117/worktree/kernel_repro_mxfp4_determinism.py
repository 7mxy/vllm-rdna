"""Regression + fix validation for the RDNA2 MXFP4 expert GEMM determinism.

Runs on the reproducing config (E=40, M=6, K=2048, N=4096, top_k=1):

  raw_single        ops.moe_mxfp4_fp8_gemm_rdna2 once per repeat   -> expected
                    run-to-run FP32 variation (~1e-7), occasionally 1 BF16 ULP
  raw_chunked       the kernel called once per 256-element K chunk -> expected
                    fully deterministic
  helper_off        rdna2_mxfp4_moe._mxfp4_fp8_gemm_deterministic with
                    VLLM_DSV4_MOE_DETERMINISTIC_KCHUNK unset         -> the
                    production path; expected nondeterministic
  helper_on         the same helper with the flag set               -> expected
                    fully deterministic (the fix)

Also reports the numerical difference between the fixed and production paths so
correctness is not silently changed beyond tolerance.

Read-only with respect to the model and production. Writes verdict.json +
determinism-report.json to ARM_OUT.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, '/opt/deepseek-v41/historical-projects/dsv4-fast-correct-dspark-20261104/runtime')

from vllm import _custom_ops as ops  # noqa: E402
from vllm.model_executor.layers.fused_moe.experts import rdna2_mxfp4_moe as M  # noqa: E402
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (  # noqa: E402
    moe_align_block_size,
)

BLOCK_KN_SIZE = 256
CFG = dict(E=40, M=6, K=2048, N=4096, top_k=1)


def e2m1_lut():
    return torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float16,
    )


def make_inputs(cfg, device):
    E, Mt, K, N, top_k = cfg['E'], cfg['M'], cfg['K'], cfg['N'], cfg['top_k']
    torch.manual_seed(31)
    x = torch.randn(Mt, K, dtype=torch.bfloat16, device=device)
    blocks = x.float().view(Mt, K // 128, 128)
    amax = blocks.abs().amax(dim=-1).clamp_min(1e-4)
    a_scales = torch.exp2(torch.ceil(torch.log2(amax / 448.0))).to(
        torch.float8_e8m0fnu
    )
    a_q = (
        blocks / a_scales.float().unsqueeze(-1)
    ).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(Mt, K)
    rng = np.random.default_rng(42)
    vals = rng.uniform(-6.0, 6.0, size=(E, K, N)).astype(np.float16)
    lut = e2m1_lut().numpy()
    diffs = np.abs(vals.astype(np.float32)[..., None] - lut[None, None, None, :])
    nibbles = diffs.argmin(axis=-1).astype(np.uint8)
    packed = np.zeros((E, K // 8, N), dtype=np.uint32)
    for i in range(8):
        packed |= nibbles[:, i::8, :].astype(np.uint32) << (i * 4)
    w = torch.from_numpy(packed).to(device)
    srng = np.random.default_rng(43)
    scales = torch.from_numpy(
        srng.integers(113, 125, size=(E, K // 32, N), dtype=np.uint8)
    ).to(device)
    topk_ids = torch.randint(0, E, (Mt, top_k), device=device, dtype=torch.int32)
    si, ei, ntp = moe_align_block_size(topk_ids, 1, E)
    return a_q, a_scales, w, scales, si, ei, ntp


def stats(outs):
    rounded = [o.to(torch.bfloat16) for o in outs]
    return dict(
        fp32_max_abs=max(float((outs[0] - o).abs().max()) for o in outs[1:]),
        fp32_max_differing=max(int((outs[0] != o).sum()) for o in outs[1:]),
        bf16_bit_identical=all(torch.equal(r, rounded[0]) for r in rounded[1:]),
        bf16_max_differing_elements=max(int((rounded[0] != r).sum()) for r in rounded[1:]),
    )


def run_raw(cfg, repeats, device, chunked):
    E, Mt, K, N, top_k = cfg['E'], cfg['M'], cfg['K'], cfg['N'], cfg['top_k']
    a_q, a_scales, w, scales, si, ei, ntp = make_inputs(cfg, device)
    outs = []
    for _ in range(repeats):
        acc = torch.zeros(Mt * top_k, N, dtype=torch.float32, device=device)
        if not chunked:
            ops.moe_mxfp4_fp8_gemm_rdna2(
                a_q, a_scales, acc, w, scales, torch.empty(0, device=device),
                si, ei, ntp, top_k, 1, False, 0,
            )
        else:
            for k0 in range(0, K, BLOCK_KN_SIZE):
                k1 = min(k0 + BLOCK_KN_SIZE, K)
                part = torch.zeros_like(acc)
                ops.moe_mxfp4_fp8_gemm_rdna2(
                    a_q[:, k0:k1].contiguous(),
                    a_scales[:, k0 // 128:k1 // 128].contiguous(),
                    part,
                    w[:, k0 // 8:k1 // 8, :].contiguous(),
                    scales[:, k0 // 32:k1 // 32, :].contiguous(),
                    torch.empty(0, device=device), si, ei, ntp, top_k, 1, False, 0,
                )
                acc += part
        outs.append(acc)
    torch.accelerator.synchronize()
    return outs


def run_helper(cfg, repeats, device, on):
    E, Mt, K, N, top_k = cfg['E'], cfg['M'], cfg['K'], cfg['N'], cfg['top_k']
    a_q, a_scales, w, scales, si, ei, ntp = make_inputs(cfg, device)
    outs = []
    for _ in range(repeats):
        if on:
            os.environ['VLLM_DSV4_MOE_DETERMINISTIC_KCHUNK'] = '1'
        else:
            os.environ.pop('VLLM_DSV4_MOE_DETERMINISTIC_KCHUNK', None)
        out = torch.zeros(Mt * top_k, N, dtype=torch.float32, device=device)
        M._mxfp4_fp8_gemm_deterministic(
            ops.moe_mxfp4_fp8_gemm_rdna2, a_q, a_scales, out, w, scales,
            si, ei, ntp, top_k, 1, device,
        )
        outs.append(out)
    torch.accelerator.synchronize()
    return outs


def main():
    device = 'cuda'
    repeats = 16
    raw_single = stats(run_raw(CFG, repeats, device, chunked=False))
    raw_chunked = stats(run_raw(CFG, repeats, device, chunked=True))
    helper_off = stats(run_helper(CFG, repeats, device, on=False))
    helper_on_outs = run_helper(CFG, repeats, device, on=True)
    helper_on = stats(helper_on_outs)
    prod_ref = run_helper(CFG, 1, device, on=False)[0]
    fix_vs_prod_max_abs = float((helper_on_outs[0] - prod_ref).abs().max())
    bf16_fix_vs_prod_differing = int(
        (helper_on_outs[0].to(torch.bfloat16) != prod_ref.to(torch.bfloat16)).sum()
    )

    out_dir = Path(os.environ.get('ARM_OUT', '/tmp'))
    out_dir.mkdir(parents=True, exist_ok=True)
    report = dict(
        config=CFG, block_kn_size=BLOCK_KN_SIZE, repeats=repeats,
        raw_single=raw_single, raw_chunked=raw_chunked,
        helper_off=helper_off, helper_on=helper_on,
        fix_vs_production_fp32_max_abs=fix_vs_prod_max_abs,
        fix_vs_production_bf16_differing=bf16_fix_vs_prod_differing,
        scope='Kernel-only GPU determinism probe; no model or production change',
    )
    (out_dir / 'determinism-report.json').write_text(json.dumps(report, indent=2))
    (out_dir / 'verdict.json').write_text(json.dumps({
        'kernel_probe_ran': True,
        'raw_single_nondeterministic': bool(raw_single['fp32_max_differing'] > 0),
        'helper_off_nondeterministic': bool(helper_off['fp32_max_differing'] > 0),
        'helper_on_deterministic': bool(helper_on['fp32_max_differing'] == 0
                                        and helper_on['bf16_bit_identical']),
    }))
    print('KERNEL_DETERMINISM_PROBE', json.dumps(report), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
