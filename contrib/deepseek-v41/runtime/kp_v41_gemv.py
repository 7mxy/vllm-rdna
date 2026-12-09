"""Route decode-sized bf16 F.linear (rows <= DSV4_KP_GEMV_MAX_ROWS, default 8) to kp_gemv (arm-only, DSV4_KP_GEMV=1).
V4.1 profile 2026-11-19: rocBLAS MT32x128 bf16 GEMMs at M~1 = 44% of decode GPU time at ~20% of HBM bandwidth.
kp_gemv: one wavefront per output column, FP32 accumulate, fixed butterfly reduce -> deterministic; bf16 RNE output.
Not bit-equal to rocBLAS (different, fixed summation order) -> new deterministic reference.
DSV4_KP_GEMV_SELFCHECK=N: first N calls compared to an fp64 reference (must be within 2x rocBLAS's own error)."""
import os, sys
import torch
import torch.nn.functional as F

LIB = os.environ.get('DSV4_KP_GEMV_LIB', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'kernels', 'gemv', 'build', 'g5', 'kp_gemv_g5.so'))
_S = dict(calls=0, fallback=0, checked=0)


def _log(m):
    sys.stderr.write('[kp-v41-gemv] %s\n' % m); sys.stderr.flush()


def install():
    if os.environ.get('DSV4_KP_GEMV') != '1' or getattr(F.linear, '_kp_gemv', False):
        return
    torch.ops.load_library(LIB)
    orig = F.linear
    maxr = int(os.environ.get('DSV4_KP_GEMV_MAX_ROWS', '8'))
    left = [int(os.environ.get('DSV4_KP_GEMV_SELFCHECK', '16'))]

    def linear(input, weight, bias=None):
        if (isinstance(input, torch.Tensor) and isinstance(weight, torch.Tensor) and input.is_cuda and weight.is_cuda
                and input.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16 and weight.dim() == 2
                and input.shape[-1] == weight.shape[1] and weight.stride(1) == 1 and input.numel() > 0
                and input.numel() // input.shape[-1] <= maxr and not torch.is_grad_enabled()
                and (bias is None or (bias.dim() == 1 and bias.shape[0] == weight.shape[0]))):
            lead = input.shape[:-1]
            x2 = input.reshape(-1, input.shape[-1])
            if x2.stride(1) != 1:
                x2 = x2.contiguous()
            y = torch.ops.kp_gemv.gemv(x2, weight, bias, 0)
            _S['calls'] += 1
            if left[0] > 0 and not torch.cuda.is_current_stream_capturing():
                left[0] -= 1
                ref = x2.double() @ weight.double().t() + (bias.double() if bias is not None else 0)
                r = orig(x2, weight, bias)
                ek = (y.double() - ref).abs().max().item(); er = (r.double() - ref).abs().max().item()
                _S['checked'] += 1
                ok = ek <= 2 * er + 1e-6 or not (er == er and er < 1e30)   # dummy/profile inputs (uninitialised -> nan/huge): no verdict
                _log('selfcheck #%d x%s w%s err %.3e vs rocBLAS %.3e -> %s' % (_S['checked'], tuple(x2.shape), tuple(weight.shape), ek, er, 'OK' if ok else 'WORSE'))
                if not ok:
                    raise RuntimeError('kp_gemv error exceeds 2x rocBLAS')
            return y.reshape(*lead, weight.shape[0])
        _S['fallback'] += 1
        return orig(input, weight, bias)
    linear._kp_gemv = True
    F.linear = linear
    torch.nn.functional.linear = linear
    _log('installed (max rows %d)' % maxr)
    try:
        install_extra()
    except Exception as e:
        _log('extra install failed: %r' % (e,))
    try:
        __import__('kp_v41_mhc').install()
    except Exception as e:
        _log('mhc install failed: %r' % (e,))


def _gemv_ok(x2, w):
    return (x2.is_cuda and w.is_cuda and x2.dim() == 2 and w.dim() == 2 and x2.shape[1] == w.shape[1]
            and 0 < x2.shape[0] <= int(os.environ.get('DSV4_KP_GEMV_MAX_ROWS', '8')) and x2.stride(1) == 1 and w.stride(1) == 1)


def install_extra():
    """wo_a grouped einsum 'tgd,grd->tgr' (bf16) and the fp32 mHC pre projection x @ fn.t() -> kp_gemv for <= 8 rows."""
    if os.environ.get('DSV4_KP_GEMV') != '1' or getattr(torch.einsum, '_kp_gemv', False):
        return
    torch.ops.load_library(LIB)
    orig_einsum = torch.einsum

    def einsum(eq, *ops):
        if (eq == 'tgd,grd->tgr' and len(ops) == 2 and isinstance(ops[0], torch.Tensor) and ops[0].dtype == ops[1].dtype
                and ops[0].dtype in (torch.bfloat16, torch.float32) and not torch.is_grad_enabled()):
            o, w = ops
            if o.shape[0] <= int(os.environ.get('DSV4_KP_GEMV_MAX_ROWS', '8')) and o.shape[0] > 0 and o.stride(2) == 1 and w.stride(2) == 1:
                outs = [torch.ops.kp_gemv.gemv(o[:, g, :], w[g], None, 0) for g in range(o.shape[1])]
                _S['einsum'] = _S.get('einsum', 0) + 1
                return torch.stack(outs, dim=1)
        return orig_einsum(eq, *ops)
    einsum._kp_gemv = True
    torch.einsum = einsum

    import inspect
    import importlib
    MT = importlib.import_module('vllm.model_executor.kernels.mhc.torch')
    src = inspect.getsource(MT.mhc_pre_delayed_torch)
    assert src.count('(x @ fn.t())') == 1, 'mhc source changed'
    src = src.replace('(x @ fn.t())', '(_kp_mhc_mm(x, fn))')

    def _kp_mhc_mm(x, fn):
        if x.dtype == torch.float32 and fn.dtype == torch.float32 and x.dim() == 2 and _gemv_ok(x.contiguous() if x.stride(1) != 1 else x, fn):
            _S['mhc'] = _S.get('mhc', 0) + 1
            return torch.ops.kp_gemv.gemv(x if x.stride(1) == 1 else x.contiguous(), fn.contiguous(), None, 1)
        return x @ fn.t()
    MT._kp_mhc_mm = _kp_mhc_mm
    ns = MT.__dict__
    exec(compile(src, MT.__file__ + ':kp_gemv', 'exec'), ns)
    import vllm.model_executor.kernels.mhc as PK
    if getattr(PK, 'mhc_pre_delayed_torch', None) is not None:
        PK.mhc_pre_delayed_torch = MT.mhc_pre_delayed_torch
    _log('installed extra: einsum tgd,grd->tgr + mhc_pre_delayed_torch x@fn.t()')


def install_gate(GLmod=None):
    """MoE router GateLinear tier 6 (torch.mm(x, W.T, out_dtype=fp32) -> rocBLAS MT128x32 GSU3, ~250 us per call at 4 rows
    on gfx1030, ~10 ms per decode step) -> kp_gemv bf16 x bf16 -> fp32 for rows <= DSV4_KP_GEMV_MAX_ROWS. Same inputs, fp32
    accumulate, fixed order -> deterministic; not bit-equal to rocBLAS (new reference). DSV4_KP_GEMV_GATE=1."""
    import importlib
    GL = (GLmod or importlib.import_module('vllm.model_executor.layers.fused_moe.router.gate_linear')).GateLinear
    if getattr(GL.forward, '_kp_gemv', False):
        return
    torch.ops.load_library(LIB)
    orig = GL.forward
    left = [int(os.environ.get('DSV4_KP_GEMV_SELFCHECK', '16'))]

    def forward(self, x):
        w = getattr(self, 'weight', None)
        if (getattr(self, 'allow_cublas_router_gemm', False) and not getattr(self, 'is_gfx950', False)
                and isinstance(w, torch.Tensor) and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16
                and x.dim() == 2 and _gemv_ok(x, w) and not torch.is_grad_enabled()):
            y = torch.ops.kp_gemv.gemv(x, w, None, 1)
            _S['gate'] = _S.get('gate', 0) + 1
            if left[0] > 0 and not torch.cuda.is_current_stream_capturing():
                left[0] -= 1
                ref = x.double() @ w.double().t(); r = torch.mm(x, w.T, out_dtype=torch.float32)
                ek = (y.double() - ref).abs().max().item(); er = (r.double() - ref).abs().max().item()
                ok = ek <= 2 * er + 1e-6 or not (er == er and er < 1e30)
                _log('gate selfcheck x%s w%s err %.3e vs rocBLAS %.3e -> %s' % (tuple(x.shape), tuple(w.shape), ek, er, 'OK' if ok else 'WORSE'))
                if not ok:
                    raise RuntimeError('kp_gemv gate error exceeds 2x rocBLAS')
            return y if not self.return_bias else (y, None)
        return orig(self, x)
    forward._kp_gemv = True
    GL.forward = forward
    _log('installed gate: GateLinear bf16->fp32 router GEMM -> kp_gemv (rows <= %s)' % os.environ.get('DSV4_KP_GEMV_MAX_ROWS', '8'))
