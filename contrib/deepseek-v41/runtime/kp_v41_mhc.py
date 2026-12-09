"""Fused delayed-mHC pre for V4.1 (arm-only, DSV4_KP_MHC=1): replaces ~100 tiny torch kernels per call with one kp_mhc
kernel (decode/short rows only, T <= DSV4_KP_MHC_MAX_ROWS=64). DSV4_KP_MHC_SELFCHECK=N compares the first N calls
against the torch reference: pre/post/comb max|diff| <= 1e-4, layer_input max|diff| <= 2 bf16 ulps of its magnitude."""
import os, sys
import torch

LIB = os.environ.get('DSV4_KP_MHC_LIB', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'kernels', 'mhc', 'build', 'm1', 'kp_mhc_m1.so'))
_S = dict(calls=0, checked=0)


def _log(m):
    sys.stderr.write('[kp-v41-mhc] %s\n' % m); sys.stderr.flush()


def install():
    if os.environ.get('DSV4_KP_MHC') != '1':
        return
    torch.ops.load_library(LIB)
    import importlib
    MT = importlib.import_module('vllm.model_executor.kernels.mhc.torch')
    import vllm.model_executor.kernels.mhc as PK
    ref = MT.mhc_pre_delayed_torch
    if getattr(ref, '_kp_mhc', False):
        return
    maxr = int(os.environ.get('DSV4_KP_MHC_MAX_ROWS', '64'))
    left = [int(os.environ.get('DSV4_KP_MHC_SELFCHECK', '16'))]

    def mhc_pre_delayed(residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value,
                        sinkhorn_repeat, pre_mix=None, x=None):
        if (x is None and residual.is_cuda and residual.dim() == 3 and residual.shape[1] == 4 and residual.is_contiguous()
                and residual.shape[0] <= maxr and fn.dtype == torch.float32 and fn.is_contiguous()
                and fn.shape == (24, 4 * residual.shape[2]) and residual.dtype in (torch.bfloat16, torch.float32)):
            post, comb, li, pre = torch.ops.kp_mhc.mhc_pre_delayed(residual, fn, hc_scale, hc_base, float(rms_eps), float(hc_pre_eps),
                                                                   float(hc_sinkhorn_eps), float(hc_post_mult_value), int(sinkhorn_repeat), pre_mix)
            _S['calls'] += 1
            if left[0] > 0 and not torch.cuda.is_current_stream_capturing():
                left[0] -= 1
                r = ref(residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value, sinkhorn_repeat, pre_mix, x)
                d = [(a.float() - b.float()).abs().max().item() for a, b in zip((post, comb, pre), (r[0], r[1], r[3]))]
                dl = (li.float() - r[2].float()).abs().max().item(); mag = r[2].float().abs().max().item()
                ok = max(d) <= 1e-4 and dl <= 2 * mag * 2 ** -8 + 1e-6
                _S['checked'] += 1
                _log('selfcheck #%d T=%d post/comb/pre maxdiff %.2e/%.2e/%.2e layer_input %.2e (mag %.2f) -> %s' % (_S['checked'], residual.shape[0], d[0], d[1], d[2], dl, mag, 'OK' if ok else 'MISMATCH'))
                if not ok:
                    raise RuntimeError('kp_mhc differs from the torch reference beyond tolerance')
            return post, comb, li, pre
        return ref(residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value, sinkhorn_repeat, pre_mix, x)
    mhc_pre_delayed._kp_mhc = True
    MT.mhc_pre_delayed_torch = mhc_pre_delayed
    PK.mhc_pre_delayed_torch = mhc_pre_delayed
    _log('installed (max rows %d)' % maxr)
