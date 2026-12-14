"""Fast lm_head for the DSpark DRAFT model only. Default OFF: DSV4_KP_DRAFT_HEAD=1.

The draft shares the target's lm_head (BF16 [32320, 4096] per TP rank). Its logits go through
LogitsProcessor._apply_head -> UnquantizedEmbeddingMethod.apply -> F.linear (rocBLAS BF16), ~7.5 ms per call at <= 4 rows
on gfx1030 (arm j16kw9). Here, only while DSparkDeepseekV4ForCausalLM.compute_logits / compute_draft_logits run, the
projection is replaced by kp_mm_stagger2 (variant 3, ~1.2 ms) cast to BF16. Its FP32 result equals
torch.mm(x, W.t(), out_dtype=float32) bit for bit (j16kw9), but it is NOT bit-identical to F.linear's BF16 output (13-146
of 32320*M logits differ by one BF16 ulp). That is acceptable for the DRAFT: greedy output is decided by the target's
verification, which is untouched; at most the draft's guesses (acceptance rate) change. Target logits never use this path.
"""
import functools
import hashlib
import importlib.abc
import json
import os
import sys
import threading

FLAG = 'DSV4_KP_DRAFT_HEAD'
LIBRARY = '/opt/deepseek-v41/kernels/kp_mm/build/s2a1/kp_mm_s2a1.so'
LIBRARY_SHA256 = '0f92ec71f4ad5fa34e723245b7b5467e80df7e0ef36ef3a23baec2777ee2fa4c'
DRAFT = 'vllm.models.deepseek_v4.amd.dspark'
LOGITS = 'vllm.model_executor.layers.logits_processor'
_local = threading.local()
_state = dict(draft_patched=False, head_patched=False, fast=0, fallback=0, written=0)


def enabled():
    return os.environ.get(FLAG) == '1'


def _marker(force=False):
    n = _state['fast']
    if force or n in (1, 10, 100, 1000) or n % 20000 == 0:
        try:
            with open(os.path.join(os.environ['ARM_OUT'], 'kp-draft-head-marker-pid%d.json' % os.getpid()), 'w') as stream:
                json.dump(dict(flag=FLAG, **_state), stream)
            _state['written'] += 1
        except Exception:
            pass


def _load():
    import torch
    if not hasattr(torch.ops, 'kp_mm_stagger2') or not hasattr(torch.ops.kp_mm_stagger2, 'mm'):
        with open(LIBRARY, 'rb') as stream:
            if hashlib.sha256(stream.read()).hexdigest() != LIBRARY_SHA256:
                raise RuntimeError('kp_draft_head: library checksum mismatch')
        torch.ops.load_library(LIBRARY)


def patch_logits(module):
    cls = module.LogitsProcessor
    original = cls._apply_head
    if getattr(original, '_kp_draft_head', False):
        return

    @functools.wraps(original)
    def apply_head(self, lm_head, hidden_states, embedding_bias):
        import torch
        weight = getattr(lm_head, 'weight', None)
        if (getattr(_local, 'draft', 0) and embedding_bias is None and weight is not None
                and hidden_states.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16
                and hidden_states.dim() == 2 and 0 < hidden_states.shape[0] <= 16
                and hidden_states.shape[1] == 4096 and weight.dim() == 2 and weight.shape[1] == 4096
                and weight.is_contiguous() and (self.head_dtype is None or self.head_dtype == hidden_states.dtype)):
            _load()
            _state['fast'] += 1
            _marker()
            return torch.ops.kp_mm_stagger2.mm(hidden_states.contiguous(), weight, 3).to(torch.bfloat16)
        if getattr(_local, 'draft', 0):
            _state['fallback'] += 1
        return original(self, lm_head, hidden_states, embedding_bias)

    apply_head._kp_draft_head = True
    cls._apply_head = apply_head
    _state['head_patched'] = True


def patch_draft(module):
    cls = getattr(module, 'DSparkDeepseekV4ForCausalLM', None)
    if cls is None:
        return
    for name in ('compute_logits', 'compute_draft_logits'):
        original = cls.__dict__.get(name)
        if original is None or getattr(original, '_kp_draft_head', False):
            continue

        def make(original):
            @functools.wraps(original)
            def scoped(self, *args, **kwargs):
                _local.draft = getattr(_local, 'draft', 0) + 1
                try:
                    return original(self, *args, **kwargs)
                finally:
                    _local.draft -= 1
            scoped._kp_draft_head = True
            return scoped

        setattr(cls, name, make(original))
    _state['draft_patched'] = True
    _marker(force=True)


def install_import_hook():
    if not enabled():
        return
    previous = tuple(sys.meta_path)
    targets = {DRAFT: patch_draft, LOGITS: patch_logits}

    class Loader(importlib.abc.Loader):
        def __init__(self, original, fn):
            self.original, self.fn = original, fn

        def create_module(self, spec):
            return self.original.create_module(spec)

        def exec_module(self, module):
            self.original.exec_module(module)
            self.fn(module)

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname not in targets:
                return None
            for finder in previous:
                method = getattr(finder, 'find_spec', None)
                spec = method(fullname, path, target) if method else None
                if spec is not None:
                    spec.loader = Loader(spec.loader, targets[fullname])
                    return spec
            return None

    sys.meta_path.insert(0, Finder())
    for name, fn in targets.items():
        if name in sys.modules:
            fn(sys.modules[name])
