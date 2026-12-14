"""ShardQ integration hook (staged, gated). Patches DeepseekV4Attention._sparse_indexer_and_attn.

Modes:
- DSV4_KP_SHARDQ_RT=1  : ROUND-TRIP identity test. kp_a2a is its own inverse (a transpose of [rank][chunk]),
  so a2a(a2a(q))==q bitwise. We round-trip q through two all-to-alls and feed the result to the original
  call. Output MUST stay bit-identical -> validates kp_a2a runs correctly in the live serve (persistent seg,
  graph context, real tensors) before any real sharding. Only on indexer layers (index_q not None), prefill.
- (future) DSV4_KP_SHARDQ=1 : real shard.

No .cu build; pure Python hook. Default OFF.
"""
import functools, os, sys, importlib.abc

MODULE = 'vllm.models.deepseek_v4.attention'
_s = {'rt': os.environ.get('DSV4_KP_SHARDQ_RT') == '1',
      'min_tokens': int(os.environ.get('DSV4_KP_SHARDQ_MIN_TOKENS', '256')),
      'calls': 0, 'errs': 0}


def _comm():
    import torch.distributed as dist
    from vllm.distributed.parallel_state import get_tp_group
    grp = get_tp_group().device_group
    sys.path.insert(0, '/opt/deepseek-v41/kernels/kp_a2a')
    import kp_a2a_comm
    return kp_a2a_comm.KpA2A.get(grp), dist.get_world_size(grp)


def _roundtrip(q, comm, world):
    # q [T, H, D] contiguous. kp_a2a chunks the flat tensor into `world` equal parts by leading dim, so T must
    # be divisible by world. Two all-to-alls == identity. Returns a tensor bitwise-equal to q (validates plumbing).
    import torch
    T = q.shape[0]
    if T % world != 0:
        return None  # skip (pad logic added once round-trip is proven)
    flat = q.reshape(-1).contiguous()
    once = comm.all_to_all(flat)
    twice = comm.all_to_all(once.contiguous())
    return twice.reshape(q.shape)


def patch(module):
    cls = module.DeepseekV4Attention
    orig = cls._sparse_indexer_and_attn
    if getattr(orig, '_kp_shardq', False):
        return

    @functools.wraps(orig)
    def wrap(self, hidden_states, index_q, index_q_scale, index_weights, q, kv, positions, out):
        try:
            if _s['rt'] and index_q is not None and hasattr(q, 'shape') and q.shape[0] >= _s['min_tokens']:
                comm, world = _comm()
                q_rt = _roundtrip(q, comm, world)
                if q_rt is not None:
                    import torch
                    if _s['calls'] < 4:  # self-check the identity on the first calls
                        ok = bool(torch.equal(q_rt.view(torch.int16) if q_rt.dtype == torch.bfloat16 else q_rt,
                                              q.view(torch.int16) if q.dtype == torch.bfloat16 else q))
                        open(os.path.join(os.environ.get('DSV4_KP_SHARDQ_RT_DIR', '/tmp'), 'rt-check.txt'), 'a').write(
                            'call%d T=%d identity=%s\n' % (_s['calls'], q.shape[0], ok))
                    _s['calls'] += 1
                    q = q_rt  # feed the round-tripped q; output must be unchanged
        except Exception as e:
            _s['errs'] += 1
            try:
                open(os.path.join(os.environ.get('DSV4_KP_SHARDQ_RT_DIR', '/tmp'), 'rt-err.txt'), 'a').write(repr(e)[:400] + '\n')
            except Exception:
                pass
        return orig(self, hidden_states, index_q, index_q_scale, index_weights, q, kv, positions, out)

    wrap._kp_shardq = True
    cls._sparse_indexer_and_attn = wrap


def install_import_hook():
    if not (os.environ.get('DSV4_KP_SHARDQ_RT') or os.environ.get('DSV4_KP_SHARDQ')):
        return
    rtd = os.environ.get('DSV4_KP_SHARDQ_RT_DIR')
    if rtd:
        os.makedirs(rtd, exist_ok=True)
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
