"""DMA all-reduce for large eager (prefill) TP all-reduces (DSV4_KP_DMA_AR=1).

Measured 2026-11-25: gred's GPU-driven host-shm exchange moves ~14 MB prefill all-reduces at ~0.8 GB/s effective (18-24 ms/call,
34% of prefill layer time) - the GPU zero-copy stores/loads over PCIe are latency bound. Here each rank DMA-copies its partial into
a pinned host slot (hipMemcpy D2H), raises a host flag, waits for the peers' flags, DMA-copies the three peer slots back (H2D) and
forms ((r0 + r1) + r2) + r3 in the value dtype with torch add_ (fp32 add + RNE per step for bf16) - the same order and per-step
rounding as kp_gred -> bitwise identical results. Host-synchronising: used only outside graph capture and for values >= MIN bytes.
Slots double-buffered by call parity; a slot is rewritten only after every peer reported reading it (done counters)."""
import mmap, os, sys, time
import numpy as np
import torch

WORLD = 4
HDR = 4096
_S = {'ex': None, 'calls': 0, 'checked': 0}


def _log(m):
    sys.stderr.write('[kp-v41-dmaar] %s\n' % m); sys.stderr.flush()


class DmaExchange:
    def __init__(self, rank, slot_bytes):
        key = os.environ.get('KP_A2A_KEY') or str(os.getppid())
        self.path = '/dev/shm/kp-v41-dmaar-%s' % key
        self.rank, self.slot = rank, slot_bytes
        size = HDR + 2 * WORLD * slot_bytes
        if rank == 0:
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600); os.ftruncate(fd, size)
            import atexit
            atexit.register(lambda p=self.path: os.path.exists(p) and os.unlink(p))
        else:
            t0 = time.time()
            while True:
                try:
                    fd = os.open(self.path, os.O_RDWR)
                    if os.fstat(fd).st_size >= size:
                        break
                    os.close(fd)
                except FileNotFoundError:
                    pass
                if time.time() - t0 > float(os.environ.get('DSV4_KP_DMAAR_CREATE_TIMEOUT_S', '1200')):   # rank0 may reach its 1st reduce late (eager/profiling)
                    raise RuntimeError('dmaar: segment not created')
                time.sleep(0.05)
        self.mm = mmap.mmap(fd, size); os.close(fd)
        self.host = torch.frombuffer(self.mm, dtype=torch.uint8)
        rc = torch.cuda.cudart().cudaHostRegister(self.host.data_ptr(), size, 0)
        if int(rc) != 0:
            raise RuntimeError('dmaar: hostRegister failed rc=%s' % rc)
        self.flags = np.frombuffer(self.mm, dtype=np.int64, count=2 * WORLD)   # ready[0..3], done[4..7]
        self.stamps = np.frombuffer(self.mm, dtype=np.float64, offset=64, count=WORLD)   # host clock when each rank published
        self.n = 0
        self.timeout = float(os.environ.get('DSV4_KP_DMA_AR_TIMEOUT_S', '120'))
        _log('rank%d up: %s slot %d MiB' % (rank, self.path, slot_bytes >> 20))

    def _slot(self, parity, r, nbytes):
        off = HDR + (parity * WORLD + r) * self.slot
        return self.host[off:off + nbytes]

    def _wait(self, idx, target):
        t0 = time.time()
        while self.flags[idx] < target:
            if time.time() - t0 > (self.timeout if getattr(self, 'n', 3) > 2 else max(self.timeout, 1500.0)):   # first calls may wait on peers' pool mapping
                raise RuntimeError('dmaar: timeout waiting flag %d >= %d (have %d)' % (idx, target, int(self.flags[idx])))

    def reduce(self, value):
        self.n += 1; n = self.n; par = n % 2
        nb = value.numel() * value.element_size()
        cur = torch.cuda.current_stream()
        tm = os.environ.get('DSV4_KP_DMA_AR_TIME') == '1'
        if tm:
            cur.synchronize(); t0 = time.perf_counter()
        for j in range(WORLD):                       # slot parity reused: every peer has read call n-2's data
            self._wait(WORLD + j, n - 2)
        mine = self._slot(par, self.rank, nb)
        mine.copy_(value.contiguous().view(-1).view(torch.uint8), non_blocking=True)
        cur.synchronize()
        if tm: t1 = time.perf_counter()
        self.stamps[self.rank] = time.perf_counter()
        self.flags[self.rank] = n
        parts = []
        for j in range(WORLD):
            if j == self.rank:
                parts.append(value.contiguous().view(-1))
                continue
            if tm: tw = time.perf_counter()
            self._wait(j, n)
            if tm and self.rank == 0:
                _S['skew'] = _S.get('skew', 0.0) + abs(self.stamps[j] - self.stamps[0])
                _S['skew_n'] = _S.get('skew_n', 0) + 1
            if tm: _S['t_wait'] = _S.get('t_wait', 0.0) + time.perf_counter() - tw
            buf = torch.empty(nb, dtype=torch.uint8, device=value.device)
            buf.copy_(self._slot(par, j, nb), non_blocking=True)
            parts.append(buf.view(value.dtype))
        acc = parts[0].clone()
        for j in range(1, WORLD):
            acc.add_(parts[j])
        cur.synchronize()                            # H2D reads of peer slots complete before we report done
        self.flags[WORLD + self.rank] = n
        if tm:
            t2 = time.perf_counter()
            _S['t_d2h'] = _S.get('t_d2h', 0.0) + t1 - t0; _S['t_all'] = _S.get('t_all', 0.0) + t2 - t0
            _S['tn'] = _S.get('tn', 0) + 1; _S['tb'] = _S.get('tb', 0) + nb
            if _S['tn'] % 400 == 0:
                k = _S['tn']
                _log('rank%d %d calls %.1f MB/call: total %.2f ms/call (d2h+sync %.2f, peer-wait %.2f, rest h2d+add %.2f)' % (
                    self.rank, k, _S['tb'] / k / 1e6, 1e3 * _S['t_all'] / k, 1e3 * _S['t_d2h'] / k, 1e3 * _S['t_wait'] / k,
                    1e3 * (_S['t_all'] - _S['t_d2h'] - _S['t_wait']) / k))
                if _S.get('skew_n'):
                    _log('rank0 mean |publish-time skew| vs peers: %.2f ms' % (1e3 * _S['skew'] / _S['skew_n']))
        return acc.view(value.shape)


def maybe_reduce(group, value):
    """Return the reduced tensor, or None to fall back to the caller's path."""
    if os.environ.get('DSV4_KP_DMA_AR') != '1' or torch.cuda.is_current_stream_capturing():
        return None
    nb = value.numel() * value.element_size()
    if nb < int(os.environ.get('DSV4_KP_DMA_AR_MIN', str(2 << 20))) or group.world_size != WORLD or not value.is_cuda:
        return None
    slot = int(os.environ.get('DSV4_KP_DMA_AR_SLOT_MIB', '64')) << 20
    if nb > slot or value.dtype not in (torch.bfloat16, torch.float32):
        return None
    if _S['ex'] is None:
        _S['ex'] = DmaExchange(group.rank_in_group, slot)
    _S['calls'] += 1
    return _S['ex'].reduce(value)
