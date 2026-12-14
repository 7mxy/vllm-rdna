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

DSV4_KP_SHM_ASYNC=1 (default off, needs the host-registered segment): two slot sets used alternately (call n uses set n % 2),
the H2D copies are enqueued non-blocking and done[rank] = n is published lazily, at the start of the next call, after the
copy event of call n has completed. A writer reuses set s at call n only when every reader has published done >= n - 2,
so a slot is never overwritten while a peer's async copy may still read it. The host no longer waits for the H2D copies,
so it can queue the following kernels while the GPU copies. Same bits as the synchronous path.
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


def _mlock(mm, size):
    """DSV4_KP_SHM_MLOCK=1: mlock a host-registered segment so page migration (compaction/reclaim) cannot move its pages;
    on gfx10 a moved userptr page evicts all KFD queues of the process (rdna_extras 6e647aeb1, ROCm rocm-systems #12528)."""
    if os.environ.get('DSV4_KP_SHM_MLOCK') != '1':
        return False
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        address = ctypes.addressof(ctypes.c_char.from_buffer(mm))
        rc = libc.mlock(ctypes.c_void_p(address), ctypes.c_size_t(size))
        _state['mlocked'] = _state.get('mlocked', 0) + (1 if rc == 0 else 0)
        if rc != 0:
            _state['mlock_errno'] = ctypes.get_errno()
        return rc == 0
    except Exception as exc:
        _state['mlock_error'] = repr(exc)[:200]
        return False


class Exchange:
    """One shared segment: header counters + WORLD slots of slot_bytes each."""

    def __init__(self, path, rank, slot_bytes, create=False, timeout=None, asynchronous=False):
        import numpy as np
        import torch
        self.rank, self.slot_bytes, self.path = rank, slot_bytes, path
        self.timeout = float(os.environ.get('DSV4_KP_SHM_TIMEOUT_S', '20')) if timeout is None else timeout
        # DSV4_KP_SHM_RS=1: reduce-scatter + all-gather through the segment (each rank sums one row slice in the canonical
        # order, then the summed slices are exchanged). Same bits; ~30% less PCIe traffic. The second slot set holds the
        # summed slices. Not combined with the async mode.
        self.rs = os.environ.get('DSV4_KP_SHM_RS') in ('1', '2') and not asynchronous
        # DSV4_KP_SHM_RS=2: pipelined variant (needs the registered segment): only the 3 row slices peers need are copied
        # D2H, each published as soon as its copy completes, while peers' slices are already being copied H2D on a
        # second stream (PCIe is full duplex). Same bits.
        self.sets = 2 if (asynchronous or self.rs) else 1
        size = HEADER + self.sets * WORLD * slot_bytes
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
        _mlock(self.mm, size)
        # ready[4], done[4], ready2[4], then chunk_ready[chunk][rank] (4 x 4) for the pipelined RS mode
        self.counters = np.frombuffer(self.mm, dtype=np.int64, count=3 * WORLD + WORLD * WORLD, offset=0)
        self.slot_sets = [[torch.frombuffer(self.mm, dtype=torch.uint8, count=slot_bytes,
                                            offset=HEADER + (b * WORLD + j) * slot_bytes) for j in range(WORLD)]
                          for b in range(self.sets)]
        self.slots = self.slot_sets[0]
        self.n = 0
        self.pending = None  # (call number, event) of the last async H2D batch, not yet published as done
        self.registered = False
        if os.environ.get('DSV4_KP_SHM_REGISTER', '1') == '1' or asynchronous:
            try:  # page-lock the mapping so D2H / H2D are direct DMA instead of staged pageable copies
                address = ctypes.addressof(ctypes.c_char.from_buffer(self.mm))
                rc = torch.cuda.cudart().cudaHostRegister(address, size, 0)
                self.registered = int(getattr(rc, 'value', rc)) == 0
            except Exception:
                self.registered = False
        self.asynchronous = asynchronous and self.registered
        self.pipe = self.rs and os.environ.get('DSV4_KP_SHM_RS') == '2' and self.registered
        self.streams = None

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

    def publish(self):
        """Raise done[rank] for the last async call once its H2D copies have completed."""
        if self.pending is not None:
            n, event = self.pending
            event.synchronize()
            self.counters[WORLD + self.rank] = n
            self.pending = None

    def reduce(self, value):
        """value: contiguous [rows, cols] BF16 or FP32 on this rank's GPU -> ordered sum r0+r1+r2+r3 (same dtype)."""
        import torch
        nbytes = value.numel() * value.element_size()
        if nbytes > self.slot_bytes:
            raise RuntimeError('kp_shm_reduce: partial larger than the slot')
        self.n += 1
        n, rank, counters = self.n, self.rank, self.counters
        raw = value.view(torch.uint8).view(-1)
        if self.rs and value.shape[0] >= WORLD:
            if self.pipe:
                return self._reduce_rs_pipe(value, raw, nbytes, n)
            return self._reduce_rs(value, raw, nbytes, n)
        if self.asynchronous:
            self.publish()
            slots = self.slot_sets[n % 2]
            self._wait(WORLD, n - 2)  # every reader finished copying this slot set at call n - 2
        else:
            slots = self.slots
            self._wait(WORLD, n - 1)
        slots[rank][:nbytes].copy_(raw)  # D2H, blocking: the data must be on the host before ready is raised
        counters[rank] = n
        self._wait(0, n)
        gathered = torch.empty((WORLD,) + tuple(value.shape), dtype=value.dtype, device=value.device)
        flat = gathered.view(torch.uint8).view(WORLD, -1)
        for j in range(WORLD):
            if j == rank:
                flat[j].copy_(raw)
            else:
                flat[j].copy_(slots[j][:nbytes], non_blocking=self.asynchronous)
        if self.asynchronous:
            event = torch.cuda.Event()
            event.record()
            self.pending = (n, event)
        else:
            counters[WORLD + rank] = n
        output = gathered[0].clone()
        for j in range(1, WORLD):
            output.add_(gathered[j])
        return output

    def _spin(self, ready):
        deadline, spins = None, 0
        while True:
            if ready():
                return
            spins += 1
            if spins & 0x3FF == 0:
                if deadline is None:
                    deadline = time.time() + self.timeout
                elif time.time() > deadline:
                    raise RuntimeError('kp_shm_reduce: pipelined barrier timeout (counters %s)' % self.counters.tolist())
                time.sleep(0)

    def _reduce_rs_pipe(self, value, raw, nbytes, n):
        import torch
        rank, counters = self.rank, self.counters
        slots, sums = self.slot_sets[0], self.slot_sets[1]
        if self.streams is None:
            self.streams = (torch.cuda.Stream(), torch.cuda.Stream())
        d2h, h2d = self.streams
        current = torch.cuda.current_stream()
        rows = value.shape[0]
        row_bytes = nbytes // rows
        bounds = [rows * j // WORLD for j in range(WORLD + 1)]
        chunk_base = 3 * WORLD
        self._wait(WORLD, n - 1)
        # 1. D2H the three slices the peers need, in the order (rank+1, rank+2, rank+3); publish each when copied
        d2h.wait_stream(current)
        pending = []
        for step in range(1, WORLD):
            j = (rank + step) % WORLD
            a, b = bounds[j] * row_bytes, bounds[j + 1] * row_bytes
            with torch.cuda.stream(d2h):
                slots[rank][a:b].copy_(raw[a:b], non_blocking=True)
                event = torch.cuda.Event()
                event.record(d2h)
            pending.append((j, event))
        # 2. H2D the peers' copies of MY slice as they become ready (overlaps with step 1 on the other copy engine)
        lo, hi = bounds[rank], bounds[rank + 1]
        part = torch.empty((WORLD, hi - lo) + tuple(value.shape[1:]), dtype=value.dtype, device=value.device)
        flat = part.view(torch.uint8).view(WORLD, -1)
        h2d.wait_stream(current)
        with torch.cuda.stream(h2d):
            flat[rank].copy_(raw[lo * row_bytes:hi * row_bytes])
        waiting = [p for p in range(WORLD) if p != rank]
        while pending or waiting:
            progressed = False
            if pending and pending[0][1].query():
                j, _ = pending.pop(0)
                counters[chunk_base + j * WORLD + rank] = n
                progressed = True
            for p in list(waiting):
                if counters[chunk_base + rank * WORLD + p] >= n:
                    with torch.cuda.stream(h2d):
                        flat[p].copy_(slots[p][lo * row_bytes:hi * row_bytes], non_blocking=True)
                    waiting.remove(p)
                    progressed = True
            if not progressed:
                self._spin(lambda: (pending and pending[0][1].query()) or any(
                    counters[chunk_base + rank * WORLD + p] >= n for p in waiting))
        current.wait_stream(h2d)
        current.wait_stream(d2h)
        mine = part[0].clone()
        for j in range(1, WORLD):
            mine.add_(part[j])
        # 3. publish my summed slice, then gather the others' summed slices
        sums[rank][:(hi - lo) * row_bytes].copy_(mine.view(torch.uint8).view(-1))  # blocking D2H
        counters[2 * WORLD + rank] = n
        output = torch.empty_like(value)
        out_flat = output.view(torch.uint8).view(-1)
        out_flat[lo * row_bytes:hi * row_bytes].copy_(mine.view(torch.uint8).view(-1))
        waiting = [p for p in range(WORLD) if p != rank]
        h2d.wait_stream(current)
        while waiting:
            for p in list(waiting):
                if counters[2 * WORLD + p] >= n:
                    a, b = bounds[p] * row_bytes, bounds[p + 1] * row_bytes
                    with torch.cuda.stream(h2d):
                        out_flat[a:b].copy_(sums[p][:b - a], non_blocking=True)
                    waiting.remove(p)
            if waiting:
                self._spin(lambda: any(counters[2 * WORLD + p] >= n for p in waiting))
        done_event = torch.cuda.Event()
        done_event.record(h2d)
        done_event.synchronize()  # my reads of the peers' slots/sums are complete before done is raised
        current.wait_stream(h2d)
        counters[WORLD + rank] = n
        return output

    def _reduce_rs(self, value, raw, nbytes, n):
        import torch
        rank, counters = self.rank, self.counters
        slots, sums = self.slot_sets[0], self.slot_sets[1]
        rows = value.shape[0]
        row_bytes = nbytes // rows
        bounds = [rows * j // WORLD for j in range(WORLD + 1)]  # fixed contiguous row slices
        self._wait(WORLD, n - 1)  # every rank finished call n - 1 (slots and sums are free)
        slots[rank][:nbytes].copy_(raw)  # D2H full partial
        counters[rank] = n
        self._wait(0, n)
        lo, hi = bounds[rank], bounds[rank + 1]
        part = torch.empty((WORLD, hi - lo) + tuple(value.shape[1:]), dtype=value.dtype, device=value.device)
        flat = part.view(torch.uint8).view(WORLD, -1)
        for j in range(WORLD):
            if j == rank:
                flat[j].copy_(raw[lo * row_bytes:hi * row_bytes])
            else:
                flat[j].copy_(slots[j][lo * row_bytes:hi * row_bytes])
        mine = part[0].clone()
        for j in range(1, WORLD):
            mine.add_(part[j])
        sums[rank][:(hi - lo) * row_bytes].copy_(mine.view(torch.uint8).view(-1))  # D2H summed slice
        counters[2 * WORLD + rank] = n
        self._wait(2 * WORLD, n)
        output = torch.empty_like(value)
        out_flat = output.view(torch.uint8).view(-1)
        for j in range(WORLD):
            a, b = bounds[j] * row_bytes, bounds[j + 1] * row_bytes
            if j == rank:
                out_flat[a:b].copy_(mine.view(torch.uint8).view(-1))
            else:
                out_flat[a:b].copy_(sums[j][:b - a])
        counters[WORLD + rank] = n
        return output


GRED_LIBRARY = '/opt/deepseek-v41/kernels/kp_gred/build/g2/kp_gred_g2.so'
GRED_SHA256 = '2d7db24a54160db543ac4df97e137ef640dd33ff069f4bd3dafafcfe91399d24'


class GpuExchange:
    """DSV4_KP_SHM_GPU=1: same segment idea, but the whole exchange runs on the GPU (kp_gred/kp_gred.cu): the kernel
    stores this rank's partial into its host slot, raises ready with a system-scope release, waits for the peers' ready,
    reads their slots directly over PCIe and forms ((r0 + r1) + r2) + r3 in the value dtype (bf16: fp32 add + RNE per
    step, as torch add_). No host copies or host waits per call. Same bits as the canonical reduce (j16kz4: bitwise eager
    and in graphs, fp32/bf16, 4..504 rows)."""

    def __init__(self, path, rank, slot_bytes, create=False):
        import hashlib
        import torch
        with open(GRED_LIBRARY, 'rb') as stream:
            if hashlib.sha256(stream.read()).hexdigest() != GRED_SHA256:
                raise RuntimeError('kp_shm_reduce: kp_gred library checksum mismatch')
        torch.ops.load_library(GRED_LIBRARY)
        self.rank, self.slot_bytes, self.path = rank, slot_bytes, path
        size = HEADER + 2 * WORLD * slot_bytes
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
        _mlock(self.mm, size)
        address = ctypes.addressof(ctypes.c_char.from_buffer(self.mm))
        self.seg = int(torch.ops.kp_gred.register_host(address, size))
        device = torch.device('cuda', torch.cuda.current_device())
        self.seq = torch.zeros(1, dtype=torch.int64, device=device)
        self.err = torch.zeros(1, dtype=torch.int32, device=device)
        self.budget = int(float(os.environ.get('DSV4_KP_SHM_TIMEOUT_S', '20')) * 100_000_000)
        self.blocks = int(os.environ.get('DSV4_KP_GRED_BLOCKS', '72'))
        self.registered = True
        self.asynchronous = False
        self.calls = 0

    def reduce(self, value):
        import torch
        self.calls += 1
        if self.calls % 2048 == 0 and not torch.cuda.is_current_stream_capturing():
            if int(self.err.item()):
                raise RuntimeError('kp_gred: in-kernel wait timeout (err %d)' % int(self.err.item()))
        return torch.ops.kp_gred.reduce(value, self.seg, self.slot_bytes, self.rank, self.seq, self.err, self.budget,
                                        self.blocks)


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
    gpu_mode = os.environ.get('DSV4_KP_SHM_GPU') == '1'
    exchange = {}

    # DSV4_KP_GRED_MAX_ROWS=<r> (with DSV4_KP_SHM_GPU=1): only values with rows <= r use the GPU exchange; larger
    # (prefill) values keep the host Exchange (j16kxa: GPU exchange for prefill was 2% slower at 59K). Default: all rows.
    gred_max_rows = int(os.environ.get('DSV4_KP_GRED_MAX_ROWS', str(1 << 30)))

    # DSV4_KP_GRED_BF16_ALL=1: BF16 values of any row count also use the GPU exchange (j16kz4: bf16 504 rows 1.66 ms on
    # the GPU path vs ~2.4 ms GPU + host stalls on the host path); FP32 above GRED_MAX_ROWS keeps the host Exchange.
    gred_bf16_all = os.environ.get('DSV4_KP_GRED_BF16_ALL') == '1'

    def get_exchange(rank, rows=0, bf16=False):
        key = 'g' if gpu_mode and (rows <= gred_max_rows or (gred_bf16_all and bf16)) else 'x'
        if key not in exchange:
            if key == 'g':
                exchange[key] = GpuExchange(_segment_path() + '-gred', rank, slot_bytes, create=(rank == 0))
            else:
                exchange[key] = Exchange(_segment_path(), rank, slot_bytes, create=(rank == 0),
                                         asynchronous=os.environ.get('DSV4_KP_SHM_ASYNC') == '1')
            _state['registered'] = exchange[key].registered
            _state['asynchronous'] = exchange[key].asynchronous
        return exchange[key]

    @functools.wraps(inner)
    def reduce(self, value):
        if (not reducer._active or self.world_size != WORLD or value.dim() != 2 or value.shape[0] <= rows_min
                or value.dtype not in (torch.bfloat16, torch.float32) or capture.current() is not None
                or value.numel() * value.element_size() > slot_bytes
                or (gpu_mode and (value.numel() * value.element_size()) % 16)):
            return inner(self, value)
        _state['calls'] += 1
        value = value.contiguous()
        output = get_exchange(self.rank_in_group, value.shape[0], value.dtype == torch.bfloat16).reduce(value)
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
