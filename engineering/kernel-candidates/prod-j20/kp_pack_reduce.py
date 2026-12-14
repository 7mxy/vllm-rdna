"""Packed canonical TP reduction for large (prefill) BF16 rows. Default OFF: DSV4_KP_PACK_REDUCE=1.

The canonical rank-ordered reduce encodes each BF16 element as one int32 per
rank (4 slots x 4 B = 16 B/element, 32 MiB at a 512-token chunk) before the RCCL
int32 all-reduce. Here two ranks share one int32 (disjoint 16-bit halves, pure
views, no arithmetic on the bits), so the same information moves in 8 B/element.
Integer sums of disjoint bit fields are exact (each half has one non-zero
contributor, so no carries). Decode then forms the SAME ordered BF16 sum:
clone rank 0, add_ rank 1, 2, 3.

Only all_reduce is used: RCCL send/recv faults on this host (arm j16kp3,
ncclDevKernel_Generic_4 HSA_STATUS_ERROR_MEMORY_FAULT), see kp_root_reduce.py.

Applies inside the canonical scope, outside graph capture, for 2-D BF16 values
with rows > DSV4_KP_PACK_ROWS (default 64). FP32 (wo_b) reduces are untouched.
DSV4_KP_PACK_SELFCHECK=<n>: first n calls per process are also reduced by the
existing canonical path and compared bitwise (mismatch raises).
"""
import functools
import importlib.abc
import json
import os
import sys

FLAG = 'DSV4_KP_PACK_REDUCE'
RUNNER = 'vllm.v1.worker.gpu.model_runner'
GROUP = 'vllm.distributed.parallel_state'
BREAKABLE = 'vllm.compilation.breakable_cudagraph'
_state = dict(installed=False, exec_calls=0, calls=0, checked=0, mismatches=0, written=0)


def enabled():
    return os.environ.get(FLAG) == '1'


def encode(value, rank):
    """[rows, cols] BF16 -> zeroed int32 [2*rows, cols] with this rank's bits in its 16-bit half."""
    import torch
    rows, cols = value.shape
    encoded = torch.zeros((2 * rows, cols), dtype=torch.int32, device=value.device)
    encoded.view(torch.int16).view(2, rows, cols, 2)[rank // 2, :, :, rank % 2].copy_(value.view(torch.int16))
    return encoded


def decode(raw, rows, cols):
    """Reduced int32 buffer -> ordered BF16 sum r0 + r1 + r2 + r3 (clone, then add_ in rank order)."""
    import torch
    gathered = raw.view(torch.bfloat16).view(2, rows, cols, 2)
    result = gathered[0, :, :, 0].clone()
    for rank in range(1, 4):
        result.add_(gathered[rank // 2, :, :, rank % 2])
    return result


def packed_reduce(inner, group, value):
    value = value.contiguous()
    rows, cols = value.shape
    return decode(inner(group, encode(value, group.rank_in_group)), rows, cols)


def _marker(force=False):
    n = _state['calls']
    if force or n in (1, 10, 100) or n % 5000 == 0:
        try:
            path = os.path.join(os.environ['ARM_OUT'], 'kp-pack-marker-pid%d.json' % os.getpid())
            with open(path, 'w') as stream:
                json.dump(dict(flag=FLAG, **_state), stream)
            _state['written'] += 1
        except Exception:
            pass


def _install():
    import torch
    import canonical_moe_reduce as reducer
    group_module = sys.modules.get(GROUP)
    brk = sys.modules.get(BREAKABLE)
    if group_module is None or brk is None:
        return
    inner = group_module.GroupCoordinator.all_reduce
    if getattr(inner, '_kp_pack', False):
        _state['installed'] = True
        return
    rows_min = int(os.environ.get('DSV4_KP_PACK_ROWS', '64'))
    selfcheck = int(os.environ.get('DSV4_KP_PACK_SELFCHECK', '0'))
    capture = brk.BreakableCUDAGraphCapture

    @functools.wraps(inner)
    def reduce(self, value):
        if (not reducer._active or self.world_size != 4 or value.dim() != 2
                or value.shape[0] <= rows_min
                or value.dtype != torch.bfloat16
                or capture.current() is not None):
            return inner(self, value)
        _state['calls'] += 1
        reference = inner(self, value) if _state['checked'] < selfcheck else None
        output = packed_reduce(inner, self, value)
        if reference is not None:
            _state['checked'] += 1
            view = torch.int16 if value.dtype == torch.bfloat16 else torch.int32
            same = bool(torch.equal(reference.contiguous().view(view), output.view(view)))
            _state['mismatches'] += 0 if same else 1
            try:
                path = os.path.join(os.environ['ARM_OUT'], 'kp-pack-selfcheck-pid%d.json' % os.getpid())
                with open(path, 'a') as stream:
                    stream.write(json.dumps(dict(n=_state['checked'], bitwise_equal=same, rank=self.rank_in_group,
                                                 shape=list(value.shape), dtype=str(value.dtype),
                                                 nonzero=int(torch.count_nonzero(output).item()))) + '\n')
            except Exception:
                pass
            if not same:
                _marker(force=True)
                raise RuntimeError('Packed reduce differs from the canonical reduce')
        _marker()
        return output

    reduce._kp_pack = True
    group_module.GroupCoordinator.all_reduce = reduce
    _state['installed'] = True


def install_module(module):
    cls = module.GPUModelRunner
    original = cls.execute_model
    if getattr(original, '_kp_pack_runner', False):
        return

    @functools.wraps(original)
    def execute(self, *args, **kwargs):
        _state['exec_calls'] += 1
        # call 1 lets the graph-safe canonical install patch the group first
        if _state['exec_calls'] >= 2 and not _state['installed']:
            _install()
        return original(self, *args, **kwargs)

    execute._kp_pack_runner = True
    cls.execute_model = execute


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
            if fullname != RUNNER:
                return None
            for finder in previous:
                method = getattr(finder, 'find_spec', None)
                spec = method(fullname, path, target) if method else None
                if spec is not None:
                    spec.loader = Loader(spec.loader)
                    return spec
            return None

    sys.meta_path.insert(0, Finder())
    if RUNNER in sys.modules:
        install_module(sys.modules[RUNNER])
