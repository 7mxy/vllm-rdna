"""Row-chunked dense FP8 linears at prefill (memory only, exact). Default OFF: DSV4_KP_DENSE_CHUNK_ROWS=<rows> (e.g. 128).

Fp8BlockScaledMMLinearKernel.apply_weights (BF16 fast path) allocates FP32 split-K partials [K/256, M, N] (384 MiB for a
510-row prefill chunk of the largest linear - the allocation that OOMs at 59K whenever headroom shrinks). Every output row
depends only on its own input row (per-row activation Q/DQ, per-element sequential K tiles, then partials.sum(dim=0), which
is bit-identical on row chunks: j16kz8, 7 shapes x 4 row counts x 4 chunk sizes). So for M > rows the call is made on row
chunks and concatenated: same bits, peak partials / (M / rows).
"""
import functools
import importlib.abc
import json
import os
import sys

FLAG = 'DSV4_KP_DENSE_CHUNK_ROWS'
MODULE = 'vllm.model_executor.kernels.linear.scaled_mm.BlockScaledMMLinearKernel'
_state = dict(patched=False, chunked=0)


def _marker(force=False):
    n = _state['chunked']
    if force or n in (1, 10, 100, 1000) or n % 50000 == 0:
        try:
            with open(os.path.join(os.environ['ARM_OUT'], 'kp-dense-chunk-marker-pid%d.json' % os.getpid()), 'w') as s:
                json.dump(dict(flag=FLAG, **_state), s)
        except Exception:
            pass


def patch(module):
    cls = module.Fp8BlockScaledMMLinearKernel
    original = cls.apply_weights
    if getattr(original, '_kp_dense_chunk', False):
        return
    rows = int(os.environ.get(FLAG, '0') or 0)
    fast = module._use_bf16_fast_path

    @functools.wraps(original)
    def apply_weights(self, layer, x, bias=None, **kwargs):
        import torch
        x2 = x.view(-1, x.shape[-1])
        if (rows > 0 and x2.shape[0] > rows and x.dtype == torch.bfloat16 and fast(layer)
                and hasattr(layer, '_dsv4_bf16_fast_scales_kn') and not kwargs
                and not torch.cuda.is_current_stream_capturing()):
            _state['chunked'] += 1
            _marker()
            outs = [original(self, layer, x2[i:i + rows], bias) for i in range(0, x2.shape[0], rows)]
            out = torch.cat([o.view(-1, o.shape[-1]) for o in outs])
            return out.view(*x.shape[:-1], out.shape[-1])
        return original(self, layer, x, bias, **kwargs)

    apply_weights._kp_dense_chunk = True
    cls.apply_weights = apply_weights
    _state['patched'] = True
    _marker(force=True)


def install_import_hook():
    if not int(os.environ.get(FLAG, '0') or 0):
        return
    previous = tuple(sys.meta_path)

    class Loader(importlib.abc.Loader):
        def __init__(self, original):
            self.original = original

        def create_module(self, spec):
            return self.original.create_module(spec)

        def exec_module(self, module):
            self.original.exec_module(module)
            patch(module)

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != MODULE:
                return None
            for finder in previous:
                method = getattr(finder, 'find_spec', None)
                spec = method(fullname, path, target) if method else None
                if spec is not None:
                    spec.loader = Loader(spec.loader)
                    return spec
            return None

    sys.meta_path.insert(0, Finder())
    if MODULE in sys.modules:
        patch(sys.modules[MODULE])
