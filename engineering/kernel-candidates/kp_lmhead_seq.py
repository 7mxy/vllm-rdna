"""Exact fast lm_head for target AND draft. Default OFF: DSV4_KP_LMHEAD_SEQ=1.

Production lm_head = LogitsProcessor._apply_head -> F.linear(h_bf16[M,4096], W_bf16[32320,4096]) -> BF16 via rocBLAS
Tensile Cijk_Alik_Bljk_BBS_BH_MT32x128x16_..._GSU1_..._SU32_SUS256 (same kernel for M = 1..16), ~7.6 ms per call.
That kernel uses ONE fp32 accumulator per output, K ascending and circular from 128 * ((n // 32) % 32), then RNE to BF16
(probe j16ky1, CPU-solved, CPU model bitwise on 6 random dumps). kp_mm_seq (kp_mm/kp_mm_seq.cu, variant 1) implements that
order: bitwise equal to F.linear for M = 1..16, two weight scales, three activation scales (j16ky2), 0.6-1.2 ms per call.
Only used when the shape is exactly the validated one (N 32320, K 4096, M <= 16, bf16, contiguous, no bias); otherwise
the original path runs. DSV4_KP_LMHEAD_SEQ_SELFCHECK=<n>: the first n eager (non-capturing) calls also run the original
and raise on any bit difference.
"""
import functools
import hashlib
import importlib.abc
import json
import os
import sys

FLAG = 'DSV4_KP_LMHEAD_SEQ'
LIBRARY = '/opt/deepseek-v41/kernels/kp_mm/build/sqa1/kp_mm_sqa1.so'
LIBRARY_SHA256 = '771ba5a5c9b5b78d7b10a8182cca721710be44df0e6c2dc170275fc88101f707'
LOGITS = 'vllm.model_executor.layers.logits_processor'
_state = dict(head_patched=False, fast=0, fallback=0, selfchecked=0, written=0)


def enabled():
    return os.environ.get(FLAG) == '1'


def _marker(force=False):
    n = _state['fast']
    if force or n in (1, 10, 100, 1000) or n % 20000 == 0:
        try:
            with open(os.path.join(os.environ['ARM_OUT'], 'kp-lmhead-seq-marker-pid%d.json' % os.getpid()), 'w') as stream:
                json.dump(dict(flag=FLAG, **_state), stream)
            _state['written'] += 1
        except Exception:
            pass


def _load():
    import torch
    if not hasattr(torch.ops, 'kp_mm_seq') or not hasattr(torch.ops.kp_mm_seq, 'mm'):
        with open(LIBRARY, 'rb') as stream:
            if hashlib.sha256(stream.read()).hexdigest() != LIBRARY_SHA256:
                raise RuntimeError('kp_lmhead_seq: library checksum mismatch')
        torch.ops.load_library(LIBRARY)


def patch_logits(module):
    cls = module.LogitsProcessor
    original = cls._apply_head
    if getattr(original, '_kp_lmhead_seq', False):
        return
    selfcheck = int(os.environ.get(FLAG + '_SELFCHECK', '0') or 0)

    @functools.wraps(original)
    def apply_head(self, lm_head, hidden_states, embedding_bias):
        import torch
        weight = getattr(lm_head, 'weight', None)
        if (embedding_bias is None and weight is not None
                and type(getattr(lm_head, 'quant_method', None)).__name__ in ('UnquantizedEmbeddingMethod', 'UnquantizedLinearMethod') and type(weight) in (torch.Tensor, torch.nn.Parameter)
                and hidden_states.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16
                and hidden_states.dim() == 2 and 0 < hidden_states.shape[0] <= 16 and hidden_states.shape[1] == 4096
                and weight.dim() == 2 and tuple(weight.shape) == (32320, 4096) and weight.is_contiguous()
                and hidden_states.device == weight.device
                and (self.head_dtype is None or self.head_dtype == hidden_states.dtype)):
            _load()
            out = torch.ops.kp_mm_seq.mm(hidden_states.contiguous(), weight, 1)
            if _state['selfchecked'] < selfcheck and not torch.cuda.is_current_stream_capturing():
                ref = original(self, lm_head, hidden_states, embedding_bias)
                if ref.dtype != out.dtype or ref.shape != out.shape or not torch.equal(ref.view(torch.int16), out.view(torch.int16)):
                    raise RuntimeError('kp_lmhead_seq: self-check mismatch (%s %s)' % (tuple(ref.shape), ref.dtype))
                _state['selfchecked'] += 1
            _state['fast'] += 1
            _marker()
            return out
        _state['fallback'] += 1
        return original(self, lm_head, hidden_states, embedding_bias)

    apply_head._kp_lmhead_seq = True
    cls._apply_head = apply_head
    _state['head_patched'] = True
    _marker(force=True)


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
            patch_logits(module)

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != LOGITS:
                return None
            for finder in previous:
                method = getattr(finder, 'find_spec', None)
                spec = method(fullname, path, target) if method else None
                if spec is not None:
                    spec.loader = Loader(spec.loader)
                    return spec
            return None

    sys.meta_path.insert(0, Finder())
    if LOGITS in sys.modules:
        patch_logits(sys.modules[LOGITS])
