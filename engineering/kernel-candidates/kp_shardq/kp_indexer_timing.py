"""Measurement-only hook: isolate the INDEXER vs the sparse-MLA ATTENTION cost in prefill, to bound the
real ShardQ ceiling before building it. ShardQ can only shard the indexer (replicated, redundant across
TP); forward_mqa is head-sharded and stays. So the achievable prefill gain is bounded by
   indexer_fraction * (1 - 1/tp) - allgather_cost.

Wraps DeepseekV4Attention._sparse_indexer_and_attn and times the two sub-calls separately with CUDA
events (per prefill call, q rows > threshold). Accumulates ms and call counts per layer-bucket; dumps a
JSON on process exit and every N calls. Default OFF: DSV4_KP_IDXTIME_DIR=<dir>. Calls the original — no
behavior change, bit-exact.
"""
import functools, json, os, sys, atexit, importlib.abc

FLAG = 'DSV4_KP_IDXTIME_DIR'
MODULE = 'vllm.models.deepseek_v4.attention'
_s = {'dir': os.environ.get(FLAG, ''),
      'min_rows': int(os.environ.get('DSV4_KP_IDXTIME_MIN_ROWS', '128')),
      'dump_every': int(os.environ.get('DSV4_KP_IDXTIME_DUMP_EVERY', '200')),
      'idx_ms': 0.0, 'attn_ms': 0.0, 'idx_calls': 0, 'attn_calls': 0,
      'rows_hist': {}, 'pid': os.getpid()}


def _dump():
    if not _s['dir']:
        return
    try:
        rec = {'pid': _s['pid'], 'indexer_ms_total': _s['idx_ms'], 'attn_ms_total': _s['attn_ms'],
               'indexer_calls': _s['idx_calls'], 'attn_calls': _s['attn_calls'],
               'indexer_ms_per_call': _s['idx_ms'] / max(1, _s['idx_calls']),
               'attn_ms_per_call': _s['attn_ms'] / max(1, _s['attn_calls']),
               'indexer_fraction_of_pair': _s['idx_ms'] / max(1e-9, _s['idx_ms'] + _s['attn_ms']),
               'rows_hist': _s['rows_hist']}
        open(os.path.join(_s['dir'], 'idxtime-pid%d.json' % _s['pid']), 'w').write(json.dumps(rec, indent=1))
    except Exception:
        pass


def patch(module):
    import torch
    cls = module.DeepseekV4Attention
    orig = cls._sparse_indexer_and_attn
    if getattr(orig, '_kp_idxtime', False):
        return

    @functools.wraps(orig)
    def wrap(self, hidden_states, index_q, index_q_scale, index_weights, q, kv, positions, out):
        rows = q.shape[0] if hasattr(q, 'shape') else 0
        do_time = (_s['dir'] and rows >= _s['min_rows'] and index_q is not None
                   and not torch.cuda.is_current_stream_capturing())
        if not do_time:
            return orig(self, hidden_states, index_q, index_q_scale, index_weights, q, kv, positions, out)
        # time the indexer sub-call and the attention sub-call separately
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        if self.indexer is not None and index_q is not None:
            q_quant = (index_q, index_q_scale) if index_q_scale is not None else index_q
            ev[0].record()
            self.indexer.indexer_op(hidden_states, q_quant, None, index_weights)
            ev[1].record()
        else:
            ev[0].record(); ev[1].record()
        self.forward_mqa(q, kv, positions, out)
        ev[2].record()
        torch.cuda.synchronize()
        idx_ms = ev[0].elapsed_time(ev[1])
        attn_ms = ev[1].elapsed_time(ev[2])
        _s['idx_ms'] += idx_ms; _s['attn_ms'] += attn_ms
        _s['idx_calls'] += 1; _s['attn_calls'] += 1
        b = str(1 << (rows.bit_length() - 1)) if rows else '0'
        h = _s['rows_hist'].setdefault(b, {'n': 0, 'idx_ms': 0.0, 'attn_ms': 0.0})
        h['n'] += 1; h['idx_ms'] += idx_ms; h['attn_ms'] += attn_ms
        if (_s['idx_calls'] % _s['dump_every']) == 0:
            _dump()
        return None  # we already ran both sub-calls (identical to orig's body)

    wrap._kp_idxtime = True
    cls._sparse_indexer_and_attn = wrap


def install_import_hook():
    if not os.environ.get(FLAG):
        return
    os.makedirs(os.environ[FLAG], exist_ok=True)
    atexit.register(_dump)
    previous = tuple(sys.meta_path)

    class Loader(importlib.abc.Loader):
        def __init__(self, o): self.o = o
        def create_module(self, spec): return self.o.create_module(spec)
        def exec_module(self, m): self.o.exec_module(m); patch(m)

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != MODULE:
                return None
            for f in previous:
                meth = getattr(f, 'find_spec', None)
                spec = meth(name, path, target) if meth else None
                if spec is not None:
                    spec.loader = Loader(spec.loader)
                    return spec
            return None
    sys.meta_path.insert(0, Finder())
    if MODULE in sys.modules:
        patch(sys.modules[MODULE])
