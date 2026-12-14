"""Prefill per-module timing (DSV4_KP_MODTIME=1): wraps DeepseekV4DecoderLayer / its attn / ffn / engram forwards; for eager calls with
>= DSV4_KP_MODTIME_MIN rows (default 256) on TP rank 0, records CUDA events and synchronizes after each module (distorts overlap; for
attribution only). Logs cumulative ms per category every 40 layer calls. Read-only for numerics."""
import os, sys
import torch

_T = {'layer': 0.0, 'attn': 0.0, 'ffn': 0.0, 'engram': 0.0, 'shared': 0.0, 'gate': 0.0, 'allreduce': 0.0, 'calls': 0, 'rows': 0}


def _log(m):
    sys.stderr.write('[kp-v41-modtime] %s\n' % m); sys.stderr.flush()


def _on(x):
    if torch.cuda.is_current_stream_capturing() or x is None or not hasattr(x, 'shape'):
        return False
    try:
        from vllm.distributed import get_tensor_model_parallel_rank
        if get_tensor_model_parallel_rank() != 0:
            return False
    except Exception:
        return False
    return x.shape[0] >= int(os.environ.get('DSV4_KP_MODTIME_MIN', '100'))


_D = {'layer': 0.0, 'attn': 0.0, 'ffn': 0.0, 'engram': 0.0, 'shared': 0.0, 'gate': 0.0, 'allreduce': 0.0, 'calls': 0, 'rows': 0, 'ar_n': 0}


def _B(rows):
    return _D if rows <= 16 else _T


def _wrap(obj_cls, name):
    orig = obj_cls.forward

    def fwd(self, *a, **k):
        x = a[0] if a else next(iter(k.values()), None)
        if not _on(x):
            return orig(self, *a, **k)
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize(); e0.record()
        out = orig(self, *a, **k)
        e1.record(); e1.synchronize()
        T = _B(x.shape[0])
        T[name] += e0.elapsed_time(e1)
        if name == 'layer':
            T['calls'] += 1; T['rows'] += x.shape[0]
            if T['calls'] % 40 == 0:
                _T_ = T
                tot = T['layer']
                _log(('DECODE ' if T is _D else 'PREFILL ') + 'after %d layer calls (%d rows avg): layer %.0f ms | attn %.0f (%.0f%%) ffn %.0f (%.0f%%) engram %.0f (%.0f%%) other %.0f (%.0f%%)' % (
                    T['calls'], T['rows'] // T['calls'], tot, T['attn'], 100 * T['attn'] / tot, T['ffn'], 100 * T['ffn'] / tot,
                    T['engram'], 100 * T['engram'] / tot, tot - T['attn'] - T['ffn'] - T['engram'],
                    100 * (tot - T['attn'] - T['ffn'] - T['engram']) / tot))
                _log('  inside ffn: shared %.0f ms | gate %.0f ms | all_reduce(all) %.0f ms' % (T['shared'], T['gate'], T['allreduce']))
        return out
    obj_cls.forward = fwd


def _wrap_ar(GC):
    orig = GC.all_reduce

    def all_reduce(self, value, *a, **k):
        if torch.cuda.is_current_stream_capturing() or value.shape[0] < int(os.environ.get('DSV4_KP_MODTIME_MIN', '100')):
            return orig(self, value, *a, **k)
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record(); out = orig(self, value, *a, **k); e1.record(); e1.synchronize()
        T = _B(value.shape[0])
        T['allreduce'] += e0.elapsed_time(e1); T['ar_n'] = T.get('ar_n', 0) + 1
        T['ar_bytes'] = T.get('ar_bytes', 0) + value.numel() * value.element_size()
        if T['ar_n'] % 400 == 0:
            from vllm.distributed import get_tensor_model_parallel_rank
            _log('%s rank%d all_reduce: %d calls, %.1f ms total, %.3f ms/call, %.3f MB/call' % ('DECODE' if T is _D else 'PREFILL', get_tensor_model_parallel_rank(), T['ar_n'],
                 T['allreduce'], T['allreduce'] / T['ar_n'], T['ar_bytes'] / T['ar_n'] / 1e6))
        return out
    GC.all_reduce = all_reduce


def install(mod):
    if os.environ.get('DSV4_KP_MODTIME') != '1':
        return
    _wrap(mod.DeepseekV4DecoderLayer, 'layer')
    _wrap(mod.DeepseekV4MoE, 'ffn')
    try:
        _wrap(mod.RocmEngram, 'engram')
    except AttributeError:
        pass
    import importlib
    v4 = importlib.import_module('vllm.models.deepseek_v4.amd.model')
    for cname, key in (('DeepseekV4MLP', 'shared'), ('GateLinear', 'gate')):
        c = getattr(v4, cname, None)
        if c is not None:
            _wrap(c, key)
    from vllm.distributed import parallel_state as ps
    _wrap_ar(ps.GroupCoordinator)
    cls_attn = mod._select_dsv4_attn_cls
    def sel(vllm_config, *a, **k):
        c = cls_attn(vllm_config, *a, **k)
        if not getattr(c, '_kp_modtime', False):
            _wrap(c, 'attn'); c._kp_modtime = True
        return c
    mod._select_dsv4_attn_cls = sel
    _log('installed')
