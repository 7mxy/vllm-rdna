"""Opt-in fp32-widened dense GEMM for prefill (DSV4_KP_DENSE_FP32=1). NOT bit-exact vs prod; default off.

Why: rocBLAS bf16 GEMM on gfx1030 lands on the slow BBS MT64x32x8 fallback (FT90: 28-32% of prefill). Widening bf16->fp32
(exact), running the fp32 GEMM and rounding back (RNE) is 2.2-2.5x faster on all 9 prefill shapes (FT94) but differs in the last
bits, so this is an opt-in fast mode until a quality check adopts it. Only bf16 F.linear calls with rows >= MIN_ROWS
(DSV4_KP_DENSE_FP32_MIN_ROWS, default 64) outside graph capture; decode / small calls go straight through."""
import os, sys
import torch
import torch.nn.functional as F

MIN = int(os.environ.get('DSV4_KP_DENSE_FP32_MIN_ROWS', '64') or 64)
_S = {'calls': 0}
_LOG = os.environ.get('DSV4_KP_DENSE_FP32_LOG') == '1'
_SEEN = set()
# DSV4_KP_DENSE_FP32_SKIP="in:out,in:out" -> leave those weight shapes on the exact bf16 path
_SKIP = {tuple(int(v) for v in x.split(':')) for x in os.environ.get('DSV4_KP_DENSE_FP32_SKIP', '').split(',') if x}


def _probe(inner, x, w, b, key):
    # one-off per shape: time bf16 vs widened (3 reps each, events), log rows/in/out
    try:
        def t(f):
            f(); s0 = torch.cuda.Event(enable_timing=True); s1 = torch.cuda.Event(enable_timing=True)
            s0.record()
            for _ in range(3):
                f()
            s1.record(); s1.synchronize(); return s0.elapsed_time(s1) / 3
        tb = t(lambda: inner(x, w, b))
        tf = t(lambda: inner(x.float(), w.float(), b.float() if b is not None else None).bfloat16())
        sys.stderr.write('[kp-v41-dense32] shape rows %d in %d out %d: bf16 %.3f ms fp32 %.3f ms (x%.2f)\n' % (key + (tb, tf, tb / max(tf, 1e-9))))
        sys.stderr.flush()
    except Exception as e:
        sys.stderr.write('[kp-v41-dense32] probe failed %r\n' % (e,))


def _cap():
    try:
        return torch.cuda.is_current_stream_capturing()
    except Exception:
        return False


def install_linear():
    if os.environ.get('DSV4_KP_DENSE_FP32') != '1' or getattr(F.linear, '_kp_d32', False):
        return
    inner = F.linear

    def linear(input, weight, bias=None):
        if (isinstance(input, torch.Tensor) and isinstance(weight, torch.Tensor) and input.dtype == torch.bfloat16
                and weight.dtype == torch.bfloat16 and input.is_cuda and input.dim() >= 2 and input.shape[-1]
                and input.numel() // input.shape[-1] >= MIN and not torch.is_grad_enabled() and not _cap()):
            key = (input.numel() // input.shape[-1], weight.shape[1], weight.shape[0])
            if key in _SKIP or (key[1], key[2]) in _SKIP:
                return inner(input, weight, bias)
            _S['calls'] += 1
            if _LOG and key not in _SEEN:
                _SEEN.add(key); _probe(inner, input, weight, bias, key)
            return inner(input.float(), weight.float(), bias.float() if bias is not None else None).bfloat16()
        return inner(input, weight, bias)
    linear._kp_d32 = True
    F.linear = linear
    torch.nn.functional.linear = linear
    if os.environ.get('DSV4_KP_DENSE_FP32_EINSUM') == '1' and not getattr(torch.einsum, '_kp_d32', False):
        inner_e = torch.einsum

        def einsum(eq, *ops):
            if (eq == 'tgd,grd->tgr' and len(ops) == 2 and all(isinstance(o, torch.Tensor) and o.dtype == torch.bfloat16 for o in ops)
                    and ops[0].shape[0] >= MIN and not _cap()):
                _S['calls'] += 1
                return inner_e(eq, ops[0].float(), ops[1].float()).bfloat16()
            return inner_e(eq, *ops)
        einsum._kp_d32 = True
        torch.einsum = einsum
        sys.stderr.write('[kp-v41-dense32] + einsum tgd,grd->tgr (wo_a) widened\n'); sys.stderr.flush()
    sys.stderr.write('[kp-v41-dense32] installed fp32-widened dense GEMM for rows >= %d (NOT bit-exact)\n' % MIN); sys.stderr.flush()
