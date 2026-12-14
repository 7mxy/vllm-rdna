"""Shared-memory ordered TP reduce for large (prefill) rows. Default OFF: DSV4_KP_SHM_REDUCE=1.

The canonical rank-ordered reduce ships every rank's partial to every rank by all-reducing a rank-stacked int32 buffer
through RCCL's SHM transport (FP32 wo_b: 32 MiB, 8.6 ms; packed BF16 MoE: 16 MiB, 4.5 ms; the transport is
bandwidth-bound at ~3.6 GiB/s, arm j16kt1). Each rank only needs the OTHER three partials. Here every rank copies its
partial to a pinned host slot in one POSIX shared-memory segment (D2H, 8 or 4 MiB), waits on a spin barrier, copies the
other three slots back (H2D) and forms exactly the canonical sum: clone rank 0, add_ rank 1, 2, 3. Bits are moved, never
recomputed, so the result is bitwise identical to the canonical reduce.

Protocol per call n (all ranks issue the same call sequence; the segment has int64 counters ready[4], done[4]):
  1. wait until done[j] >= n-1 for all j   (everyone finished READING call n-1, so slots may be overwritten)
  2. D2H own partial -> slot[rank] (blocking), then ready[rank] = n
  3. wait until ready[j] >= n for all j
  4. H2D slot[j] -> gathered[j] for j != rank (blocking); own partial is taken from the GPU
  5. done[rank] = n; return gathered[0] + gathered[1] + gathered[2] + gathered[3] in that order
x86 stores are ordered, data is written before its counter. A wait that exceeds DSV4_KP_SHM_TIMEOUT_S (20) raises.

Scope (same as kp_pack_reduce): inside the canonical scope, outside graph capture, 2-D values with rows >
DSV4_KP_SHM_ROWS (64), BF16 or FP32, world size 4. Everything else takes the existing path.
DSV4_KP_SHM_SELFCHECK=<n>: the first n calls per process are also reduced by the existing path and compared bitwise.
The segment is /dev/shm/dsv4-kp-shm-<key>, key = DSV4_KP_SHM_KEY or the parent (engine core) pid; rank 0 creates it.
"""
import ctypes
import functools
import importlib.abc
import json
import mmap
import os
import sys
import time

FLAG = 'DSV4_KP_SHM_REDUCE'
RUNNER = 'vllm.v1.worker.gpu.model_runner'
GROUP = 'vllm.distributed.parallel_state'
BREAKABLE = 'vllm.compilation.breakable_cudagraph'
HEADER = 4096
WORLD = 4
_state = dict(installed=False, exec_calls=0, calls=0, checked=0, mismatches=0, registered=None, wait_ms=0.0)


def enabled():
    return os.environ.get(FLAG) == '1'


def _unlink_quietly(path):
    try:
        os.unlink(path)
    except OSError:
        pass


def _remove_stale_segments(keep):
    """Segments are keyed by the engine-core pid; drop those whose pid is gone (each is ~80 MiB of RAM)."""
    try:
        for name in os.listdir('/dev/shm'):
            if not name.startswith('dsv4-kp-shm-') or '/dev/shm/' + name == keep:
                continue
            key = name[len('dsv4-kp-shm-'):]
            if key.isdigit() and not os.path.exists('/proc/' + key):
                _unlink_quietly('/dev/shm/' + name)
    except OSError:
        pass


class Exchange:
    """One shared segment: header counters + WORLD slots of slot_bytes each."""

    def __init__(self, path, rank, slot_bytes, create=False, timeout=None):
        import numpy as np
        import torch
        self.rank, self.slot_bytes, self.path = rank, slot_bytes, path
        self.timeout = float(os.environ.get('DSV4_KP_SHM_TIMEOUT_S', '20')) if timeout is None else timeout
        size = HEADER + WORLD * slot_bytes
        if create:
            _remove_stale_segments(path)
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
            os.ftruncate(fd, size)
            import atexit
            atexit.register(_unlink_quietly, path)
        else:
            deadline = time.time() + 60
            while True:
                try:
                    fd = os.open(path, os.O_RDWR)
                    if os.fstat(fd).st_size >= size:
                        break
                    os.close(fd)
                except FileNotFoundError:
                    pass
                if time.time() > deadline:
                    raise RuntimeError('kp_shm_reduce: segment %s not created by rank 0' % path)
                time.sleep(0.05)
        self.mm = mmap.mmap(fd, size)
        os.close(fd)
        self.counters = np.frombuffer(self.mm, dtype=np.int64, count=2 * WORLD, offset=0)  # ready[4], done[4]
        self.slots = [torch.frombuffer(self.mm, dtype=torch.uint8, count=slot_bytes, offset=HEADER + j * slot_bytes)
                      for j in range(WORLD)]
        self.n = 0
        self.registered = False
        if os.environ.get('DSV4_KP_SHM_REGISTER', '1') == '1':
            try:  # page-lock the mapping so D2H / H2D are direct DMA instead of staged pageable copies
                address = ctypes.addressof(ctypes.c_char.from_buffer(self.mm))
                rc = torch.cuda.cudart().cudaHostRegister(address, size, 0)
                self.registered = int(getattr(rc, 'value', rc)) == 0
            except Exception:
                self.registered = False

    def _wait(self, base, target):
        counters, deadline, spins = self.counters, None, 0
        started = time.perf_counter()
        while True:
            if (counters[base] >= target and counters[base + 1] >= target and counters[base + 2] >= target
                    and counters[base + 3] >= target):
                _state['wait_ms'] += (time.perf_counter() - started) * 1e3
                return
            spins += 1
            if spins & 0x3FF == 0:
                if deadline is None:
                    deadline = time.time() + self.timeout
                elif time.time() > deadline:
                    raise RuntimeError('kp_shm_reduce: barrier timeout (call %d, counters %s)' % (target, counters.tolist()))
                time.sleep(0)

    def reduce(self, value):
        """value: contiguous [rows, cols] BF16 or FP32 on this rank's GPU -> ordered sum r0+r1+r2+r3 (same dtype)."""
        import torch
        nbytes = value.numel() * value.element_size()
        if nbytes > self.slot_bytes:
            raise RuntimeError('kp_shm_reduce: partial larger than the slot')
        self.n += 1
        n, rank, counters = self.n, self.rank, self.counters
        raw = value.view(torch.uint8).view(-1)
        self._wait(WORLD, n - 1)
        self.slots[rank][:nbytes].copy_(raw)
        counters[rank] = n
        self._wait(0, n)
        gathered = torch.empty((WORLD,) + tuple(value.shape), dtype=value.dtype, device=value.device)
        flat = gathered.view(torch.uint8).view(WORLD, -1)
        for j in range(WORLD):
            if j == rank:
                flat[j].copy_(raw)
            else:
                flat[j].copy_(self.slots[j][:nbytes])
        counters[WORLD + rank] = n
        output = gathered[0].clone()
        for j in range(1, WORLD):
            output.add_(gathered[j])
        return output


def _segment_path():
    key = os.environ.get('DSV4_KP_SHM_KEY') or str(os.getppid())
    return '/dev/shm/dsv4-kp-shm-%s' % key


def _marker(force=False):
    n = _state['calls']
    if force or n in (1, 10, 100) or n % 5000 == 0:
        try:
            with open(os.path.join(os.environ['ARM_OUT'], 'kp-shm-marker-pid%d.json' % os.getpid()), 'w') as stream:
                json.dump(dict(flag=FLAG, **_state), stream)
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
    if getattr(inner, '_kp_shm', False):
        _state['installed'] = True
        return
    rows_min = int(os.environ.get('DSV4_KP_SHM_ROWS', '64'))
    selfcheck = int(os.environ.get('DSV4_KP_SHM_SELFCHECK', '0'))
    slot_bytes = int(os.environ.get('DSV4_KP_SHM_SLOT_MIB', '20')) << 20
    capture = brk.BreakableCUDAGraphCapture
    exchange = {}

    def get_exchange(rank):
        if 'x' not in exchange:
            exchange['x'] = Exchange(_segment_path(), rank, slot_bytes, create=(rank == 0))
            _state['registered'] = exchange['x'].registered
        return exchange['x']

    @functools.wraps(inner)
    def reduce(self, value):
        if (not reducer._active or self.world_size != WORLD or value.dim() != 2 or value.shape[0] <= rows_min
                or value.dtype not in (torch.bfloat16, torch.float32) or capture.current() is not None
                or value.numel() * value.element_size() > slot_bytes):
            return inner(self, value)
        _state['calls'] += 1
        value = value.contiguous()
        output = get_exchange(self.rank_in_group).reduce(value)
        if _state['checked'] < selfcheck:
            _state['checked'] += 1
            reference = inner(self, value)
            view = torch.int16 if value.dtype == torch.bfloat16 else torch.int32
            same = bool(torch.equal(reference.contiguous().view(view), output.view(view)))
            _state['mismatches'] += 0 if same else 1
            try:
                with open(os.path.join(os.environ['ARM_OUT'], 'kp-shm-selfcheck-pid%d.json' % os.getpid()), 'a') as stream:
                    stream.write(json.dumps(dict(n=_state['checked'], bitwise_equal=same, rank=self.rank_in_group,
                                                 shape=list(value.shape), dtype=str(value.dtype))) + '\n')
            except Exception:
                pass
            if not same:
                _marker(force=True)
                raise RuntimeError('Shared-memory reduce differs from the canonical reduce')
        _marker()
        return output

    reduce._kp_shm = True
    group_module.GroupCoordinator.all_reduce = reduce
    _state['installed'] = True


def install_module(module):
    cls = module.GPUModelRunner
    original = cls.execute_model
    if getattr(original, '_kp_shm_runner', False):
        return

    @functools.wraps(original)
    def execute(self, *args, **kwargs):
        _state['exec_calls'] += 1
        # call 1 lets the graph-safe canonical install patch the group first
        if _state['exec_calls'] >= 2 and not _state['installed']:
            _install()
        return original(self, *args, **kwargs)

    execute._kp_shm_runner = True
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
