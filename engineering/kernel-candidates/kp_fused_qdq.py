"""Fused dynamic FP8 activation quantize for decode. Default OFF: DSV4_KP_FUSED_QDQ=1.

Replaces the ~16-kernel torch chain in `_dynamic_fp8_qdq` / `_dynamic_fp8_quantize` (322 + 86 calls per decode
step) with one kernel from the isolated library fused_qdq/build/a3/kp_fused_qdq_a3.so (source kp_fused_qdq.cu),
which evaluates the same scalar expressions with the same c10 conversions. Bitwise identical by construction and
checked: DSV4_KP_FQ_SELFCHECK=<n> compares the first n eager calls per (kind, shape, dtype) against the original
chain and raises on any differing bit. Ineligible inputs (not CUDA, dtype other than BF16/FP32) use the original.
"""
import functools
import hashlib
import importlib.abc
import json
import os
import sys

FLAG = 'DSV4_KP_FUSED_QDQ'
LIBRARY = '/opt/deepseek-v41/kernels/fused_qdq/build/a3/kp_fused_qdq_a3.so'
LIBRARY_SHA256 = 'eee1536667341c9fb39ec706e4a45bec91da9d952662341ba2fff69e9c52f599'
TARGETS = {
    'vllm.model_executor.kernels.linear.scaled_mm.BlockScaledMMLinearKernel': ('_dynamic_fp8_qdq',),
    'vllm.model_executor.kernels.linear.scaled_mm.rdna2_w8a16_fp8_block': ('_dynamic_fp8_qdq',),
    'vllm.model_executor.layers.fused_moe.experts.rdna2_mxfp4_moe': ('_dynamic_fp8_qdq', '_dynamic_fp8_quantize'),
    'vllm.models.deepseek_v4.amd.rdna.attention': ('_dynamic_fp8_qdq',),
}
_state = dict(loaded=False, patched=[], qdq=0, quantize=0, fallback=0, checked=0, mismatches=0, capture_calls=0)
_checks = {}
# DSV4_KP_FQ_LIB=2 selects the library with the wide variant for prefill-sized inputs (no element cap).
LIB2 = os.environ.get('DSV4_KP_FQ_LIB') == '2'
# With LIB=2: 0 = auto (wide above 4096 blocks), 1 = one thread per block, 2 = wide (64 threads per block) for every size.
# Arm j16kt9: in a replayed graph the wide variant costs 6.6 us (qdq + cast) / 3.5 us (quantize) at decode sizes, against
# 50 / 31.5 us for one thread per block; both are bitwise identical to the torch chain (arms j16kq9, j16kt9).
VARIANT = int(os.environ.get('DSV4_KP_FQ_VARIANT', '0'))
LIBRARY2 = '/opt/deepseek-v41/kernels/fused_qdq/build/a5/kp_fused_qdq_a5.so'
LIBRARY2_SHA256 = '46212e66e6fabf56e9bd19598ef2e8138098691dd3735d3b0375fdbde4932976'
_MAX_ELEMS = int(os.environ.get('DSV4_KP_FQ_MAX_ELEMS', str(1 << 40 if LIB2 else 64 * 4096)))


def enabled():
    return os.environ.get(FLAG) == '1'


def load_library():
    if _state['loaded']:
        return
    import torch
    path, expected = (LIBRARY2, LIBRARY2_SHA256) if LIB2 else (LIBRARY, LIBRARY_SHA256)
    with open(path, 'rb') as stream:
        digest = hashlib.sha256(stream.read()).hexdigest()
    if digest != expected:
        raise RuntimeError('kp_fused_qdq library checksum mismatch')
    torch.ops.load_library(path)
    _state['loaded'] = True


def _marker(force=False):
    n = _state['qdq'] + _state['quantize']
    if force or n in (1, 10, 100, 1000) or n % 20000 == 0:
        try:
            with open(os.path.join(os.environ['ARM_OUT'], 'kp-fq-marker-pid%d.json' % os.getpid()), 'w') as stream:
                json.dump(dict(flag=FLAG, keys=len(_checks), **_state), stream)
        except Exception:
            pass


def _eligible(x, block):
    import torch
    # one thread per block: faster than the chain for decode-sized inputs, slower for 512-row prefill chunks
    return (x.is_cuda and x.dtype in (torch.bfloat16, torch.float32) and x.dim() >= 1 and block > 0
            and x.shape[-1] % block == 0 and 0 < x.numel() <= _MAX_ELEMS)


def _capturing():
    import torch
    if torch.cuda.is_current_stream_capturing():
        return True
    brk = sys.modules.get('vllm.compilation.breakable_cudagraph')
    return brk is not None and brk.BreakableCUDAGraphCapture.current() is not None


def _want_check(kind, x):
    limit = int(os.environ.get('DSV4_KP_FQ_SELFCHECK', '0'))
    if limit <= 0:
        return False
    if _capturing():
        _state['capture_calls'] += 1
        return False
    key = (kind, tuple(x.shape), str(x.dtype))
    if key not in _checks and len(_checks) >= 256:
        return False
    done = _checks.get(key, 0)
    if done >= limit:
        return False
    _checks[key] = done + 1
    return True


def _same(a, b):
    import torch
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    view = {1: torch.uint8, 2: torch.int16, 4: torch.int32}[a.element_size()]
    left, right = a.contiguous().view(view), b.contiguous().view(view)
    if a.dtype == torch.float32:  # a block with inf/NaN input is NaN in both; only the NaN payload may differ
        return bool(((left == right) | (a.isnan() & b.isnan())).all())
    return bool(torch.equal(left, right))


def _fail(kind, x):
    _state['mismatches'] += 1
    _marker(force=True)
    raise RuntimeError('kp_fused_qdq %s differs from the torch chain for shape %s %s' % (kind, tuple(x.shape), x.dtype))


def make_qdq(original):
    import torch

    @functools.wraps(original)
    def qdq(x, block_size=128):
        if not _eligible(x, block_size):
            _state['fallback'] += 1
            return original(x, block_size)
        load_library()
        _state['qdq'] += 1
        output = (torch.ops.kp_fused_qdq2.qdq(x.contiguous(), int(block_size), VARIANT) if LIB2
                  else torch.ops.kp_fused_qdq.qdq(x.contiguous(), int(block_size)))
        if _want_check('qdq', x):
            _state['checked'] += 1
            if not _same(output, original(x, block_size)):
                _fail('qdq', x)
        _marker()
        return output

    qdq._kp_fq = True
    return qdq


def make_quantize(original):
    import torch

    @functools.wraps(original)
    def quantize(x, block_size=128):
        if not _eligible(x, block_size):
            _state['fallback'] += 1
            return original(x, block_size)
        load_library()
        _state['quantize'] += 1
        quantized, scale = (torch.ops.kp_fused_qdq2.quantize(x.contiguous(), int(block_size), VARIANT) if LIB2
                            else torch.ops.kp_fused_qdq.quantize(x.contiguous(), int(block_size)))
        if _want_check('quantize', x):
            _state['checked'] += 1
            reference, reference_scale = original(x, block_size)
            if not (_same(quantized, reference) and _same(scale, reference_scale)):
                _fail('quantize', x)
        _marker()
        return quantized, scale

    quantize._kp_fq = True
    return quantize


def install_module(module):
    for name in TARGETS.get(module.__name__, ()):
        original = getattr(module, name, None)
        if original is None or getattr(original, '_kp_fq', False):
            continue
        setattr(module, name, make_quantize(original) if name.endswith('quantize') else make_qdq(original))
        _state['patched'].append(module.__name__.rsplit('.', 1)[-1] + '.' + name)


def install_import_hook():
    if not enabled():
        return
    previous = tuple(sys.meta_path)

    class Loader(importlib.abc.Loader):
        def __init__(self, original):
            self.original = original

        def create_module(self, spec):
            return self.original.create_module(spec)

        def exec_module(self, module):
            self.original.exec_module(module)
            install_module(module)

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname not in TARGETS:
                return None
            for finder in previous:
                method = getattr(finder, 'find_spec', None)
                spec = method(fullname, path, target) if method else None
                if spec is not None:
                    spec.loader = Loader(spec.loader)
                    return spec
            return None

    sys.meta_path.insert(0, Finder())
    for name in TARGETS:
        if name in sys.modules:
            install_module(sys.modules[name])
