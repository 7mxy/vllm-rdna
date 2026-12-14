"""Run the decode attention-output (wo_b) TP reduce INSIDE the captured graph. Default OFF: DSV4_KP_WOB_INLINE=1.

Production sets VLLM_DSV4_WO_B_EAGER_REDUCE=1, so `_wo_b_rankstack_reduce_eager` is an @eager_break_during_capture break:
every decode step ends a graph segment, runs this small reduce eagerly and starts a new segment, 43 times (one per layer).
With VLLM_DSV4_WO_B_REDUCE_MODE=plain_fp32 the function body is `output.copy_(tensor_model_parallel_all_reduce(partial))`,
and inside the attention scope that all-reduce is the graph-safe canonical (rank-ordered, static-buffer) reduce, which the
MoE already runs inside the graph. This hook keeps the identical body (including the J15 scope wrapper) and only drops the
eager-break decorator, so the same ops are captured instead of run eagerly. Same arithmetic, same bits by construction;
the 59K checks decide.
"""
import importlib.abc
import json
import os
import sys

FLAG = 'DSV4_KP_WOB_INLINE'
TARGET = 'vllm.models.deepseek_v4.amd.rdna.attention'
NAME = '_wo_b_rankstack_reduce_eager'
_state = dict(installed=False, source=None)


def enabled():
    return os.environ.get(FLAG) == '1'


def install_module(module):
    cls = getattr(module, 'DeepseekV4RDNAAttention', None)
    if cls is None or getattr(cls.__dict__.get(NAME), '_kp_wob_inline', False):
        return
    current = cls.__dict__.get(NAME)
    if current is None:
        return
    # J15 installs decorate(scoped(inner)): keep the scoped wrapper, drop only the outer eager-break decorator.
    body = getattr(current, '__wrapped__', None)
    if body is None:
        raise RuntimeError('kp_wob_inline: expected an eager-break wrapper with __wrapped__')
    if getattr(body, '_stagej15_scoped', False):
        _state['source'] = 'stagej15_scoped'
    elif os.environ.get('DSV4_STAGEJ15_SCOPE_FIX') == '1':
        raise RuntimeError('kp_wob_inline: J15 scope fix requested but not applied before this hook')
    else:
        _state['source'] = 'raw'

    def inline(self, *args, **kwargs):
        return body(self, *args, **kwargs)

    inline._kp_wob_inline = True
    inline.__wrapped__ = body
    setattr(cls, NAME, inline)
    _state['installed'] = True
    try:
        with open(os.path.join(os.environ['ARM_OUT'], 'kp-wob-inline-marker-pid%d.json' % os.getpid()), 'w') as stream:
            json.dump(dict(flag=FLAG, **_state), stream)
    except Exception:
        pass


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
