"""Batch-invariant split count for the RDNA2 sparse MLA decode kernel. Default OFF: DSV4_KP_ATTN_SPLIT=1.

The vLLM kernel picks num_splits = min(32, 288 // (B * H/4)) from the number of decode queries B, so a query's attention
output depends on how many other queries are in the batch (B=4 c1 spec-3: 18 splits; B=16 c4: 4 splits). Here, for B > 4,
the call goes to kp_attn (kp_attn/kp_attn_decode.cu: a copy of the decode kernel with an explicit split count) with the
B=4 split count, so every query is computed exactly as in a c1 step. B <= 4 keeps the original rule (forced_splits=0),
identical to vLLM (j16ky7: copy == original bit for bit at B 1..16; forced(B=16) == four B=4 calls bit for bit).
Faster too: 16 queries 287 -> 197 us per layer.
"""
import hashlib
import importlib.abc
import inspect
import json
import os
import sys
import textwrap
import threading

FLAG = 'DSV4_KP_ATTN_SPLIT'
LIBRARY = '/opt/deepseek-v41/kernels/kp_attn/build/ka1/kp_attn_ka1.so'
LIBRARY_SHA256 = 'c16fee142992e64521637542a41781b956e17152cc6606b37a86bb4854684195'
MODULE = 'vllm.v1.attention.ops.rocm_rdna2_mla_sparse'
_state = dict(patched=False, forced=0, original=0, written=0, shapes={})
_loaded = []
_local = threading.local()
BATCHED_FLAG = 'DSV4_KP_ATTN_BATCHED'


def _marker(force=False):
    n = _state['forced'] + _state['original']
    if force or n in (1, 10, 100, 1000) or n % 20000 == 0:
        try:
            with open(os.path.join(os.environ['ARM_OUT'], 'kp-attn-split-marker-pid%d.json' % os.getpid()), 'w') as stream:
                json.dump(dict(flag=FLAG, **_state), stream)
            _state['written'] += 1
        except Exception:
            pass


def _load():
    if _loaded:
        return
    import torch
    with open(LIBRARY, 'rb') as stream:
        if hashlib.sha256(stream.read()).hexdigest() != LIBRARY_SHA256:
            raise RuntimeError('kp_attn_split: library checksum mismatch')
    torch.ops.load_library(LIBRARY)
    _loaded.append(True)


def _kp_decode(*args):
    import torch
    q = args[0]
    B, H = int(q.shape[0]), int(q.shape[1])
    key = '%dx%d' % (B, H)
    _state['shapes'][key] = _state['shapes'].get(key, 0) + 1
    forced = getattr(_local, 'forced', 0)
    if forced:
        _load()
        _state['batched'] = _state.get('batched', 0) + 1
        _marker()
        torch.ops.kp_attn.decode(*args, int(forced))
    elif B > 4 and os.environ.get(FLAG) == '1':
        _load()
        _state['forced'] += 1
        _marker()
        torch.ops.kp_attn.decode(*args, int(torch.ops.kp_attn.default_splits(4, H)))
    else:
        _state['original'] += 1
        _marker()
        torch.ops._rocm_C.sparse_mla_decode_rdna2(*args)


def patch(module):
    original = module._hip_sparse_attn_decode
    if getattr(original, '_kp_attn_split', False):
        return
    source = textwrap.dedent(inspect.getsource(original))
    call = 'torch.ops._rocm_C.sparse_mla_decode_rdna2('
    if source.count(call) != 1:
        raise RuntimeError('kp_attn_split: unexpected _hip_sparse_attn_decode source')
    source = source.replace(call, '_kp_attn_split_decode(')
    namespace = dict(module.__dict__)
    namespace['_kp_attn_split_decode'] = _kp_decode
    exec(compile(source, module.__file__ + ':kp_attn_split', 'exec'), namespace)
    fn = namespace['_hip_sparse_attn_decode']
    fn._kp_attn_split = True
    module._hip_sparse_attn_decode = fn
    for name, mod in list(sys.modules.items()):  # rebind modules that imported the name before us
        if mod is not None and getattr(mod, '_hip_sparse_attn_decode', None) is original:
            setattr(mod, '_hip_sparse_attn_decode', fn)
    _state['patched'] = True
    _marker(force=True)


def _batched_single_query_call(loop):
    """Replacement for the correctness chain's per-query decode loop (canonical_native_attention / stagej_canonical_mla
    .single_query_call): one launch over all queries with the split count a single-query call uses, so every query's
    CTAs, rows and combine are exactly those of its own single-query launch. Only when `original` is our patched
    function (otherwise the original loop runs)."""
    def single_query_call(original, kwargs):
        if not getattr(original, '_kp_attn_split', False) or kwargs['q'].shape[0] <= 1:
            return loop(original, kwargs)
        import torch
        _load()
        _local.forced = int(torch.ops.kp_attn.default_splits(1, int(kwargs['q'].shape[1])))
        try:
            return original(**kwargs)
        finally:
            _local.forced = 0
    single_query_call._kp_attn_batched = True
    return single_query_call


def _install_batched():
    for name in ('canonical_native_attention', 'stagej_canonical_mla'):
        try:
            module = __import__(name)
        except Exception:
            continue
        if not getattr(module.single_query_call, '_kp_attn_batched', False):
            module.single_query_call = _batched_single_query_call(module.single_query_call)
            _state.setdefault('batched_modules', []).append(name)


def install_import_hook():
    if os.environ.get(FLAG) != '1' and os.environ.get(BATCHED_FLAG) != '1':
        return
    if os.environ.get(BATCHED_FLAG) == '1':
        _install_batched()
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
