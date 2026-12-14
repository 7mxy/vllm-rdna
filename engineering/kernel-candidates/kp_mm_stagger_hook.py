"""Default-OFF exact small-M BF16->FP32 torch.mm substitution.

Only eligible contiguous BF16 A[M,4096] and transposed-contiguous B[4096,N]
with known N are replaced. All other calls retain their original implementation.
No prefill row expansion, weight copies, persistent workspace or KV change.
"""
import functools
import hashlib
import json
import os
from pathlib import Path
import sys

FLAG = 'DSV4_KP_MM_STAGGER'
LIBRARY = '/opt/deepseek-v41/kernels/kp_mm/build/as1/kp_mm_as1.so'
LIBRARY_SHA256 = 'b49e37fadddd49e21f1cdd9f4162119aa36d373c0ff5ff8519f386260d0ab8c3'
_state = dict(installed=False, calls=0, fallback=0, checked=0, mismatches=0, capture_calls=0, variants={})
_checks = {}


def _capturing(torch):
    if torch.cuda.is_current_stream_capturing():
        return True
    module = sys.modules.get('vllm.compilation.breakable_cudagraph')
    return module is not None and module.BreakableCUDAGraphCapture.current() is not None


def _marker(force=False):
    if force or _state['calls'] in (1, 10, 100, 1000) or _state['calls'] % 20000 == 0:
        root = os.environ.get('ARM_OUT')
        if root:
            with (Path(root) / f'kp-mm-stagger-marker-pid{os.getpid()}.json').open('w') as stream:
                json.dump(dict(flag=FLAG, library=LIBRARY, library_sha256=LIBRARY_SHA256, **_state), stream)


def _eligible(torch, a, b, out_dtype, out, max_m):
    return (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)
            and out is None and out_dtype == torch.float32
            and a.is_cuda and b.is_cuda and a.device == b.device
            and a.dtype == b.dtype == torch.bfloat16
            and a.layout == b.layout == torch.strided
            and a.dim() == b.dim() == 2 and 0 < a.shape[0] <= max_m
            and a.shape[1] == b.shape[0] == 4096 and b.shape[1] in (64, 160, 512, 1024, 2048)
            and a.is_contiguous() and b.stride() == (1, 4096)
            and not (a.is_conj() or b.is_conj() or a.is_neg() or b.is_neg())
            and not (torch.is_grad_enabled() and (a.requires_grad or b.requires_grad))
            and not torch.is_autocast_enabled('cuda'))


def install():
    if os.environ.get(FLAG) != '1':
        return
    import torch
    if getattr(torch.mm, '_kp_mm_stagger', False):
        return
    max_m = int(os.environ.get('DSV4_KP_MM_MAX_M', '4'))
    limit = int(os.environ.get('DSV4_KP_MM_SELFCHECK', '0'))
    if not 1 <= max_m <= 16 or limit < 0:
        raise ValueError('Invalid stagger GEMM admission settings')
    if hashlib.sha256(Path(LIBRARY).read_bytes()).hexdigest() != LIBRARY_SHA256:
        raise RuntimeError('Stagger GEMM library checksum mismatch')
    torch.ops.load_library(LIBRARY)
    original = torch.mm
    rows16 = os.environ.get('DSV4_KP_MM_POLICY') == 'rows16'
    if rows16 and max_m < 16:
        raise ValueError('DSV4_KP_MM_POLICY=rows16 requires DSV4_KP_MM_MAX_M=16')

    @functools.wraps(original)
    def mm(input, mat2, *, out_dtype=None, out=None):
        if not _eligible(torch, input, mat2, out_dtype, out, max_m) or (
                rows16 and input.shape[0] > 12 and mat2.shape[1] == 2048):  # BLAS is faster there (j16ky3)
            _state['fallback'] += 1
            kwargs = {}
            if out_dtype is not None:
                kwargs['out_dtype'] = out_dtype
            if out is not None:
                kwargs['out'] = out
            return original(input, mat2, **kwargs)
        m, n = input.shape[0], mat2.shape[1]
        # DSV4_KP_MM_POLICY=rows16 (j16ky3: all variants bitwise for M 1..16 x every N): above 4 rows N=160 takes v3.
        variant = 0 if n == 64 or (m <= 4 and n == 160) else 3
        output = torch.ops.kp_mm_stagger.mm(input, mat2.t(), variant)
        _state['calls'] += 1
        key = f'{m}x4096x{n}:v{variant}'
        _state['variants'][key] = _state['variants'].get(key, 0) + 1
        if _capturing(torch):
            _state['capture_calls'] += 1
        elif _checks.get(key, 0) < limit:
            reference = original(input, mat2, out_dtype=out_dtype)
            _checks[key] = _checks.get(key, 0) + 1
            _state['checked'] += 1
            if not torch.equal(output.view(torch.int32), reference.view(torch.int32)):
                _state['mismatches'] += 1
                _marker(force=True)
                raise RuntimeError('Stagger GEMM bit mismatch: ' + key)
        _marker()
        return output

    mm._kp_mm_stagger = True
    torch.mm = mm
    _state['installed'] = True
    _marker(force=True)
