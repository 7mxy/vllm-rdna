"""Root-gather canonical TP reduction for large (prefill) rows. Default OFF: DSV4_KP_ROOT_REDUCE=1.

The canonical rank-ordered reduce moves a zero-padded rank-major int32 buffer
(4x rows, 16 B/element for BF16, 32 MiB at a 512-token chunk) through an RCCL
ring all-reduce so that every rank can form ((r0+r1)+r2)+r3 itself. Measured
(arm j16kp2): 86 such collectives = 737 ms of a 1627 ms prefill step.

Here ranks 1..3 send their native-dtype partial to rank 0, rank 0 forms the
SAME ordered sum with the SAME tensor ops (clone of r0, then add_ r1, r2, r3 in
the native dtype), and the result is broadcast bit-for-bit. Arithmetic and
order are unchanged; only who computes it and the bytes moved change.

Applies only inside the canonical scope (canonical_moe_reduce._active), outside
graph capture, for 2-D BF16/FP32 values with rows > DSV4_KP_ROOT_ROWS (default 64).
DSV4_KP_ROOT_SELFCHECK=<n>: first n calls per process are also reduced by the
existing canonical path and compared bitwise (mismatch raises).
"""
import functools
import importlib.abc
import json
import os
import sys

FLAG = 'DSV4_KP_ROOT_REDUCE'
RUNNER = 'vllm.v1.worker.gpu.model_runner'
GROUP = 'vllm.distributed.parallel_state'
BREAKABLE = 'vllm.compilation.breakable_cudagraph'
_state = dict(installed=False, exec_calls=0, calls=0, checked=0, mismatches=0, written=0)


def enabled():
    return os.environ.get(FLAG) == '1'


def ordered_root_sum(own, received):
    """Exactly canonical ordered_sum: clone rank 0, add ranks 1..n in order."""
    result = own.clone()
    for other in received:
        result.add_(other)
    return result


def root_reduce(group, value):
    import torch
    comm = group.device_communicator.pynccl_comm
    rank, world = group.rank_in_group, group.world_size
    value = value.contiguous()
    if rank == 0:
        received = torch.empty((world - 1,) + tuple(value.shape), dtype=value.dtype, device=value.device)
        comm.group_start()
        for source in range(1, world):
            comm.recv(received[source - 1], source)
        comm.group_end()
        output = ordered_root_sum(value, received)
    else:
        comm.send(value, 0)
        output = torch.empty_like(value)
    comm.broadcast(output, 0)
    return output


def _marker(force=False):
    n = _state['calls']
    if force or n in (1, 10, 100) or n % 5000 == 0:
        try:
            path = os.path.join(os.environ['ARM_OUT'], 'kp-root-marker-pid%d.json' % os.getpid())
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
    if getattr(inner, '_kp_root', False):
        _state['installed'] = True
        return
    rows_min = int(os.environ.get('DSV4_KP_ROOT_ROWS', '64'))
    selfcheck = int(os.environ.get('DSV4_KP_ROOT_SELFCHECK', '0'))
    capture = brk.BreakableCUDAGraphCapture

    @functools.wraps(inner)
    def reduce(self, value):
        if (not reducer._active or self.world_size != 4 or value.dim() != 2
                or value.shape[0] <= rows_min
                or value.dtype not in (torch.bfloat16, torch.float32)
                or capture.current() is not None
                or getattr(self.device_communicator, 'pynccl_comm', None) is None):
            return inner(self, value)
        _state['calls'] += 1
        reference = inner(self, value) if _state['checked'] < selfcheck else None
        output = root_reduce(self, value)
        if reference is not None:
            _state['checked'] += 1
            view = torch.int16 if value.dtype == torch.bfloat16 else torch.int32
            same = bool(torch.equal(reference.contiguous().view(view), output.view(view)))
            _state['mismatches'] += 0 if same else 1
            try:
                path = os.path.join(os.environ['ARM_OUT'], 'kp-root-selfcheck-pid%d.json' % os.getpid())
                with open(path, 'a') as stream:
                    stream.write(json.dumps(dict(n=_state['checked'], bitwise_equal=same, rank=self.rank_in_group,
                                                 shape=list(value.shape), dtype=str(value.dtype),
                                                 nonzero=int(torch.count_nonzero(output).item()))) + '\n')
            except Exception:
                pass
            if not same:
                _marker(force=True)
                raise RuntimeError('Root-gather reduce differs from the canonical reduce')
        _marker()
        return output

    reduce._kp_root = True
    group_module.GroupCoordinator.all_reduce = reduce
    _state['installed'] = True


def install_module(module):
    cls = module.GPUModelRunner
    original = cls.execute_model
    if getattr(original, '_kp_root_runner', False):
        return

    @functools.wraps(original)
    def execute(self, *args, **kwargs):
        _state['exec_calls'] += 1
        # call 1 lets the graph-safe canonical install patch the group first
        if _state['exec_calls'] >= 2 and not _state['installed']:
            _install()
        return original(self, *args, **kwargs)

    execute._kp_root_runner = True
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
