"""Shape instrumentation for the ShardQ integration. Default OFF: DSV4_KP_SHARDQ_PROBE_DIR=<dir>. Wraps
DeepseekV4Attention._sparse_indexer_and_attn and dumps the shapes/dtypes of its tensors + the live attn
metadata for the first few PREFILL calls (q rows > 512), so the integration is written against real shapes.
Measurement only; no behavior change (calls the original)."""
import functools, json, os, sys, importlib.abc

FLAG = 'DSV4_KP_SHARDQ_PROBE_DIR'
MODULE = 'vllm.models.deepseek_v4.attention'
_s = {'n': 0, 'dir': os.environ.get(FLAG, ''), 'cap': int(os.environ.get('DSV4_KP_SHARDQ_PROBE_CAP', '6'))}


def _sh(t):
    try:
        return [list(t.shape), str(t.dtype), ('contig' if t.is_contiguous() else 'noncontig')] if hasattr(t, 'shape') else str(type(t))
    except Exception:
        return None if t is None else str(type(t))


def patch(module):
    cls = module.DeepseekV4Attention
    orig = cls._sparse_indexer_and_attn
    if getattr(orig, '_kp_probe', False):
        return

    @functools.wraps(orig)
    def wrap(self, hidden_states, index_q, index_q_scale, index_weights, q, kv, positions, out):
        try:
            from vllm.forward_context import get_forward_context
            am = get_forward_context().attn_metadata
            # skip warmup/dummy runs (attn_metadata is None/empty there); capture only real prefill calls
            if _s['n'] < _s['cap'] and hasattr(q, 'shape') and q.shape[0] > 64 and isinstance(am, dict) and len(am) > 0 and index_q is not None:
                amrec = {}
                if isinstance(am, dict):
                    for k, v in am.items():
                        amrec[str(k)] = {f: _sh(getattr(v, f, None)) for f in
                                         ('slot_mapping', 'query_start_loc', 'seq_lens', 'block_table',
                                          'num_actual_tokens', 'num_reqs', 'num_decodes', 'num_prefills')}
                rec = dict(call=_s['n'], prefix=getattr(self, 'prefix', '?'),
                           hidden=_sh(hidden_states), index_q=_sh(index_q), index_q_scale=_sh(index_q_scale),
                           index_weights=_sh(index_weights), q=_sh(q), kv=_sh(kv), positions=_sh(positions),
                           out=_sh(out), attn_md=amrec)
                open(os.path.join(_s['dir'], 'shapes-%d-pid%d.json' % (_s['n'], os.getpid())), 'w').write(
                    json.dumps(rec, indent=1, default=str))
                _s['n'] += 1
        except Exception as e:
            try:
                open(os.path.join(_s['dir'], 'probe-err.txt'), 'a').write(repr(e)[:400] + '\n')
            except Exception:
                pass
        return orig(self, hidden_states, index_q, index_q_scale, index_weights, q, kv, positions, out)

    wrap._kp_probe = True
    cls._sparse_indexer_and_attn = wrap


def install_import_hook():
    if not os.environ.get(FLAG):
        return
    os.makedirs(_s['dir'], exist_ok=True)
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
