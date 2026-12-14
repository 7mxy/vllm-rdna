"""Lab-only scoping (DSV4_KP_ATTNKEY_PROBE=1): can each layer's eager decode attention segment be replayed as a recorded graph?

Wraps DeepseekV41ROCMAiterMLAAttention._forward_decode. For one layer (first seen) and decode batches, describes every input:
tensors by (data_ptr, shape, stride, dtype) and python scalars by value, recursively over the two metadata dataclasses. Counts,
per field, how often it differs from the previous call with the same row count. Fields that change every step must either be
staged into fixed buffers or make the segment unreplayable. Logs every 300 calls. No effect on outputs."""
import collections, dataclasses, os, sys
import torch

ON = os.environ.get('DSV4_KP_ATTNKEY_PROBE') == '1'
_S = {'layer': None, 'prev': {}, 'chg': collections.Counter(), 'n': 0}


def _log(m):
    sys.stderr.write('[kp-v41-attnkey] %s\n' % m); sys.stderr.flush()


def _desc(x, name, out, depth=0):
    if isinstance(x, torch.Tensor):
        out[name] = (x.data_ptr(), tuple(x.shape), tuple(x.stride()), str(x.dtype))
    elif isinstance(x, (int, float, bool, str)) or x is None:
        out[name] = x
    elif dataclasses.is_dataclass(x) and depth < 3:
        for f in dataclasses.fields(x):
            _desc(getattr(x, f.name, None), name + '.' + f.name, out, depth + 1)
    elif isinstance(x, (list, tuple)) and depth < 3 and len(x) <= 8:
        for i, v in enumerate(x):
            _desc(v, '%s[%d]' % (name, i), out, depth + 1)
    else:
        out[name] = type(x).__name__


def install(module):
    if not ON:
        return
    cls = module.DeepseekV41ROCMAiterMLAAttention
    orig = cls._forward_decode

    def _forward_decode(self, *a, **k):
        if _S['layer'] is None:
            _S['layer'] = id(self)
        if id(self) == _S['layer'] and not torch.cuda.is_current_stream_capturing():
            d = {}
            for i, v in enumerate(a):
                _desc(v, 'a%d' % i, d)
            for nm, v in k.items():
                _desc(v, nm, d)
            q0 = a[0] if a else k.get('q')
            key = q0.shape[0] if isinstance(q0, torch.Tensor) else -1
            p = _S['prev'].get(key)
            if p is not None:
                for f_ in set(d) | set(p):
                    if d.get(f_) != p.get(f_):
                        _S["chg"][f_] += 1
            _S['prev'][key] = d
            _S['n'] += 1
            if _S['n'] % 300 == 0 and (not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0):
                _log('calls %d fields %d: changed %s' % (_S['n'], len(d), sorted(_S['chg'].items(), key=lambda kv: -kv[1])[:40]))
        return orig(self, *a, **k)
    cls._forward_decode = _forward_decode
    _log('installed: decode attention input-stability probe')
