"""Row-tiled dense FP8 linear for prefill chunks above 512 rows. Default OFF: DSV4_KP_ROWTILE=<rows> (e.g. 512).

The BF16 fast path of Fp8BlockScaledMMLinearKernel.apply_weights allocates an FP32 K-tile partials buffer
[num_k_tiles, rows, N] (BlockScaledMMLinearKernel.py:197). At 512 rows it is up to ~400 MiB; at 1024 rows it doubles and
the first 59K request runs out of memory (arm j16kr4). Rows are independent in that path (per-row-block quantize, per-row
GEMM, per-row K-tile sum), so the input is processed in slices of DSV4_KP_ROWTILE rows and the outputs concatenated.
With the tile at 512 every slice is exactly what a 512-row chunk computes, so results are bitwise identical.

Only inputs with more rows than the tile, BF16 dtype and the fast-path layer attributes are touched.
DSV4_KP_ROWTILE_SELFCHECK=<n>: on the first n calls with 128 < rows <= tile, the same input is also computed in
128-row slices and compared bitwise with the untiled result (raises on a difference).
"""
import functools
import importlib.abc
import json
import os
import sys

FLAG = 'DSV4_KP_ROWTILE'
TARGET = 'vllm.model_executor.kernels.linear.scaled_mm.BlockScaledMMLinearKernel'
_state = dict(installed=False, tiled_calls=0, slices=0, checked=0, mismatches=0, max_rows=0)


def enabled():
    return os.environ.get(FLAG, '').isdigit() and int(os.environ[FLAG]) >= 32


def _marker(force=False):
    n = _state['tiled_calls'] + _state['checked']
    if force or n in (1, 10, 100) or n % 5000 == 0:
        try:
            with open(os.path.join(os.environ['ARM_OUT'], 'kp-rowtile-marker-pid%d.json' % os.getpid()), 'w') as stream:
                json.dump(dict(flag=FLAG, tile=int(os.environ[FLAG]), **_state), stream)
        except Exception:
            pass


def tiled(original, self, layer, x, bias, kwargs, tile):
    import torch
    x2d = x.reshape(-1, x.shape[-1])
    parts = [original(self, layer, x2d[start:start + tile], bias, **kwargs) for start in range(0, x2d.shape[0], tile)]
    out = torch.cat([p.reshape(-1, p.shape[-1]) for p in parts], dim=0)
    return out.view(*x.shape[:-1], out.shape[-1]), len(parts)


def install_module(module):
    import torch
    cls = module.Fp8BlockScaledMMLinearKernel
    original = cls.apply_weights
    if getattr(original, '_kp_rowtile', False):
        return
    tile = int(os.environ[FLAG])
    selfcheck = int(os.environ.get('DSV4_KP_ROWTILE_SELFCHECK', '0'))
    fast = module._use_bf16_fast_path

    @functools.wraps(original)
    def apply_weights(self, layer, x, bias=None, **kwargs):
        if x.dtype != torch.bfloat16 or not hasattr(layer, '_dsv4_bf16_fast_scales_kn') or not fast(layer):
            return original(self, layer, x, bias, **kwargs)
        rows = x.numel() // x.shape[-1]
        if rows > tile:
            output, count = tiled(original, self, layer, x, bias, kwargs, tile)
            _state['tiled_calls'] += 1
            _state['slices'] += count
            _state['max_rows'] = max(_state['max_rows'], rows)
            _marker()
            return output
        output = original(self, layer, x, bias, **kwargs)
        if _state['checked'] < selfcheck and rows > 128 and not torch.cuda.is_current_stream_capturing():
            _state['checked'] += 1
            other, _ = tiled(original, self, layer, x, bias, kwargs, 128)
            view = {2: torch.int16, 4: torch.int32}[output.element_size()]
            same = other.dtype == output.dtype and bool(torch.equal(other.contiguous().view(view), output.contiguous().view(view)))
            _state['mismatches'] += 0 if same else 1
            _marker(force=not same)
            if not same:
                raise RuntimeError('kp_rowtile: row-tiled dense linear differs from the untiled result')
            _marker()
        return output

    apply_weights._kp_rowtile = True
    cls.apply_weights = apply_weights
    _state['installed'] = True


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
            if fullname != TARGET:
                return None
            for finder in previous:
                method = getattr(finder, 'find_spec', None)
                spec = method(fullname, path, target) if method else None
                if spec is not None:
                    spec.loader = Loader(spec.loader)
                    return spec
            return None

    sys.meta_path.insert(0, Finder())
    if TARGET in sys.modules:
        install_module(sys.modules[TARGET])
