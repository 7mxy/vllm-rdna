"""GPU-only ordered reduce for the in-graph (captured) canonical TP reduces. Default OFF: DSV4_KP_GRED_GRAPH=1.

The graph-safe canonical reduce (stageh_canonical_tp.canonical) encodes this rank's partial into a rank-stacked int32
buffer, all-reduces it through RCCL, decodes and forms r0 + r1 + r2 + r3 in the value dtype. Here, before
stageh_canonical_tp.install_group binds it, `canonical` is wrapped: values with rows <= DSV4_KP_GRED_GRAPH_MAX_ROWS (64)
and a 16-byte-multiple size go through kp_shm_reduce.GpuExchange on its own segment (<shm>-gredg) instead; the result is
the same ordered sum (j16kz4: bitwise eager and in captured graphs). Everything else, and the static (eager-break) output
variant, keeps the original arithmetic path. Must be installed before the graph-safe canonical install runs.
"""
import functools
import json
import os

FLAG = 'DSV4_KP_GRED_GRAPH'
_state = dict(installed=False, calls=0, fallback=0)
_exchange = {}


def _marker(force=False):
    n = _state['calls']
    if force or n in (1, 10, 100, 1000) or n % 20000 == 0:
        try:
            with open(os.path.join(os.environ['ARM_OUT'], 'kp-gred-graph-marker-pid%d.json' % os.getpid()), 'w') as stream:
                json.dump(dict(flag=FLAG, **_state), stream)
        except Exception:
            pass


def install():
    if os.environ.get(FLAG) != '1':
        return
    import stageh_canonical_tp as tp
    import kp_shm_reduce
    original = tp.canonical
    if getattr(original, '_kp_gred_graph', False):
        return
    max_rows = int(os.environ.get('DSV4_KP_GRED_GRAPH_MAX_ROWS', '64'))
    slot_bytes = int(os.environ.get('DSV4_KP_SHM_SLOT_MIB', '20')) << 20

    @functools.wraps(original)
    def canonical(orig_all_reduce, self, value, buffers, static=False):
        import torch
        nbytes = value.numel() * value.element_size()
        if (static or self.world_size != 4 or value.dim() != 2 or value.shape[0] > max_rows or nbytes % 16
                or value.dtype not in (torch.bfloat16, torch.float32) or nbytes > slot_bytes):
            _state['fallback'] += 1
            return original(orig_all_reduce, self, value, buffers, static=static)
        if 'g' not in _exchange:
            rank = self.rank_in_group
            _exchange['g'] = kp_shm_reduce.GpuExchange(kp_shm_reduce._segment_path() + '-gredg', rank, slot_bytes,
                                                       create=(rank == 0))
        _state['calls'] += 1
        _marker()
        return _exchange['g'].reduce(value.contiguous())

    canonical._kp_gred_graph = True
    tp.canonical = canonical
    _state['installed'] = True
    _marker(force=True)
