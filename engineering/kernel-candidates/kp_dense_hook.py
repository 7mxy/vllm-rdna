"""Exact faster dense FP8 partials for 9..16-row decode steps (c3/c4). Default OFF: DSV4_KP_DENSE_ROWS=1.

vllm._custom_ops.gemm_w8a16_fp8_dense (BF16 split-K partials path) is replaced by kp_dense.partials variant 0 (2 columns per
thread, 128 threads, prefetch 8; kp_dense/kp_dense.cu) only when 9 <= M <= 16 and (K, N) is one of the shapes where it is
faster (j16kz6: 1024x8192 74->51 us, 2048x4096 75->52, 4096x1536 61->47). Same per-output arithmetic: bitwise equal to the
vLLM op for all tested shapes and M 1..16 (j16kz5/kz6). Everything else keeps the original op.
"""
import functools
import hashlib
import importlib.abc
import json
import os
import sys

FLAG = 'DSV4_KP_DENSE_ROWS'
LIBRARY = '/opt/deepseek-v41/kernels/kp_dense/build/d2/kp_dense_d2.so'
LIBRARY_SHA256 = 'd82f28357802c4996e8e8acf4202fe1f1caeb7c742ea8d83422b6d9075d7274e'
MODULE = 'vllm._custom_ops'
SHAPES = {(1024, 8192), (2048, 4096), (4096, 1536)}
_state = dict(patched=False, fast=0, written=0)
_loaded = []


def _marker(force=False):
    n = _state['fast']
    if force or n in (1, 10, 100, 1000) or n % 50000 == 0:
        try:
            with open(os.path.join(os.environ['ARM_OUT'], 'kp-dense-rows-marker-pid%d.json' % os.getpid()), 'w') as s:
                json.dump(dict(flag=FLAG, **_state), s)
            _state['written'] += 1
        except Exception:
            pass


def _load():
    if _loaded:
        return
    import torch
    with open(LIBRARY, 'rb') as stream:
        if hashlib.sha256(stream.read()).hexdigest() != LIBRARY_SHA256:
            raise RuntimeError('kp_dense_hook: library checksum mismatch')
    torch.ops.load_library(LIBRARY)
    _loaded.append(True)


def patch(module):
    original = module.gemm_w8a16_fp8_dense
    if getattr(original, '_kp_dense', False):
        return

    @functools.wraps(original)
    def gemm(a, b_q_weight, b_scales, c, group_size):
        import torch
        if (a.dtype == torch.bfloat16 and c.dtype == torch.float32 and c.dim() == 3 and a.dim() == 2
                and 9 <= a.shape[0] <= 16 and (a.shape[1], b_q_weight.shape[1]) in SHAPES and a.is_contiguous()
                and b_q_weight.dtype == torch.uint8 and b_q_weight.is_contiguous() and b_scales.dtype == torch.float32
                and c.is_contiguous() and b_q_weight.data_ptr() % 4 == 0):
            _load()
            _state['fast'] += 1
            _marker()
            torch.ops.kp_dense.partials(a, b_q_weight, b_scales, c, int(group_size), 0)
            return None
        return original(a, b_q_weight, b_scales, c, group_size)

    gemm._kp_dense = True
    module.gemm_w8a16_fp8_dense = gemm
    _state['patched'] = True
    _marker(force=True)


def install_import_hook():
    if os.environ.get(FLAG) != '1':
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
