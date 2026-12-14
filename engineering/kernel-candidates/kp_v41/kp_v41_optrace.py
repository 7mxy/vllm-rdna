"""Op attribution for kernel trims (DSV4_KP_OPTRACE=1, lab only, eager runs): on rank 0, the N-th model forward with
exactly T tokens (DSV4_KP_OPTRACE_T, default 4 = c1 decode with 3 drafts; DSV4_KP_OPTRACE_N, default 60) runs under a
TorchDispatchMode that records every dispatched op (name, arg shapes/dtypes, short source stack inside vllm/kp files)
to DSV4_KP_OPTRACE_OUT (json). Read-only observer: values unchanged."""
import os, sys, json, traceback
import torch
from torch.utils._python_dispatch import TorchDispatchMode

_S = dict(n=0, done=False)


def _desc(a):
    if isinstance(a, torch.Tensor):
        return '%s%s%s' % (str(a.dtype).replace('torch.', ''), list(a.shape), '' if a.is_contiguous() else 'nc')
    if isinstance(a, (list, tuple)):
        return '[' + ','.join(_desc(x) for x in a[:4]) + (',..' if len(a) > 4 else '') + ']'
    return type(a).__name__ if not isinstance(a, (int, float, bool, str, type(None))) else repr(a)[:20]


class _Rec(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        st = [f for f in traceback.extract_stack(limit=40)[:-2]
              if ('vllm' in f.filename or 'kp_' in f.filename) and '_python_dispatch' not in f.filename and 'kp_v41_optrace' not in f.filename]
        self.ops.append(dict(op=str(func), args=[_desc(a) for a in args][:6],
                             stack=['%s:%d %s' % (os.path.basename(f.filename), f.lineno, f.name) for f in st[-4:]]))
        return func(*args, **kwargs)


def install(m):
    cls = m.DeepseekV4Model
    if getattr(cls.forward, '_kp_optrace', False):
        return
    orig = cls.forward
    T = int(os.environ.get('DSV4_KP_OPTRACE_T', '4'))
    N = int(os.environ.get('DSV4_KP_OPTRACE_N', '60'))
    out = os.environ.get('DSV4_KP_OPTRACE_OUT', '/tmp/kp-optrace.json')

    def forward(self, input_ids, positions, *a, **k):
        try:
            import torch.distributed as dist
            r0 = (not dist.is_initialized()) or dist.get_rank() == 0
        except Exception:
            r0 = True
        t = positions.shape[-1] if positions is not None else -1
        if _S['done'] or not r0 or t != T or torch.cuda.is_current_stream_capturing():
            return orig(self, input_ids, positions, *a, **k)
        _S['n'] += 1
        if _S['n'] != N:
            return orig(self, input_ids, positions, *a, **k)
        rec = _Rec()
        with rec:
            res = orig(self, input_ids, positions, *a, **k)
        _S['done'] = True
        json.dump(dict(T=T, N=N, n_ops=len(rec.ops), ops=rec.ops), open(out, 'w'))
        sys.stderr.write('[kp-v41-optrace] wrote %d ops to %s\n' % (len(rec.ops), out)); sys.stderr.flush()
        return res
    forward._kp_optrace = True
    cls.forward = forward
    sys.stderr.write('[kp-v41-optrace] installed (T=%d N=%d)\n' % (T, N)); sys.stderr.flush()
