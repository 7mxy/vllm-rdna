"""Pipelined reduce-scatter / all-gather DMA all-reduce for V4.1 prefill-size TP reduces (1-32 MB), opt-in.

Same bits as kp_v41_dmaar / kp_gred: every element is ((r0 + r1) + r2) + r3 in the value dtype (torch add_, fp32 add + RNE per
step for bf16). Only the movement changes:
  current DMA path : D2H full n, wait, H2D 3 x n, add                       -> 4n bytes over PCIe per rank, serial
  this path        : D2H the 3 slices peers need (3n/4) while H2D'ing the peers' copies of my slice (3n/4) on a second
                     stream (PCIe is full duplex), add my slice, D2H my summed slice (n/4), H2D the 3 summed slices (3n/4)
                     -> 2.5n bytes per rank, the two big phases overlapped, sub-chunked (DSV4_KP_DMA_RS_CHUNKS) so the
                        first peer bytes start moving before the whole slice is on the host.
Design follows the V4 prod SHM_RS=2 exchange (prod-j33/kp_shm_reduce.py _reduce_rs_pipe, bitwise in prod) with sub-chunks.
Host-synchronising; eager only (callers keep graph-captured reduces on kp_gred).

Segment: /dev/shm/kp-v41-dmaars-<key>, HEADER + 2 sets x WORLD x slot (set 0 = partial slices, set 1 = summed slices).
Counters (int64): done[W] | sums_ready[W] | chunk_ready[W slices][W src] (value = n * 64 + chunks_published).
Env: DSV4_KP_DMA_AR_RS=1 (enable via the lab kp_v41_dmaar wrapper), DSV4_KP_DMA_RS_MIN (bytes, default 1 MiB),
DSV4_KP_DMA_RS_CHUNKS (1..32, default 4), DSV4_KP_DMA_RS_SLOT_MIB (default 64)."""
import ctypes, mmap, os, sys, time

WORLD = 4
HEADER = 4096
_S = {'ex': None, 'calls': 0}


def _log(m):
    sys.stderr.write('[kp-v41-dmaars] %s\n' % m); sys.stderr.flush()


class RsExchange:
    def __init__(self, rank, slot_bytes, key=None, timeout=None):
        import numpy as np
        import torch
        key = key or os.environ.get('KP_A2A_KEY') or str(os.getppid())
        self.path = '/dev/shm/kp-v41-dmaars-%s' % key
        self.rank, self.slot = rank, slot_bytes
        self.timeout = float(os.environ.get('DSV4_KP_DMA_AR_TIMEOUT_S', '120')) if timeout is None else timeout
        self.chunks = max(1, min(32, int(os.environ.get('DSV4_KP_DMA_RS_CHUNKS', '4'))))
        size = HEADER + 2 * WORLD * slot_bytes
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
                if time.time() - t0 > float(os.environ.get('DSV4_KP_DMAAR_CREATE_TIMEOUT_S', '1200')):
                    raise RuntimeError('dmaars: segment not created')
                time.sleep(0.05)
        self.mm = mmap.mmap(fd, size); os.close(fd)
        self.host = torch.frombuffer(self.mm, dtype=torch.uint8)
        rc = torch.cuda.cudart().cudaHostRegister(self.host.data_ptr(), size, 0)
        if int(getattr(rc, 'value', rc)) != 0:
            raise RuntimeError('dmaars: hostRegister failed rc=%s' % rc)
        self.c = np.frombuffer(self.mm, dtype=np.int64, count=2 * WORLD + WORLD * WORLD)
        self.n = 0
        self.streams = None
        _log('rank%d up: %s slot %d MiB, %d sub-chunks' % (rank, self.path, slot_bytes >> 20, self.chunks))

    # counters
    def _done(self, r): return self.c[r]
    def _sumrdy_idx(self, r): return WORLD + r
    def _chunk_idx(self, slice_j, src): return 2 * WORLD + slice_j * WORLD + src

    def _slot(self, s, r, a, b):
        off = HEADER + (s * WORLD + r) * self.slot
        return self.host[off + a:off + b]

    def _spin(self, ok, what):
        t0, spins = None, 0
        while not ok():
            spins += 1
            if spins & 0x3FF == 0:
                if t0 is None:
                    t0 = time.time()
                elif time.time() - t0 > self.timeout:
                    raise RuntimeError('dmaars: timeout waiting %s (counters %s)' % (what, self.c.tolist()))
                time.sleep(0)

    def reduce(self, value):
        import torch
        value = value.contiguous()
        shape = value.shape
        v2 = value.view(value.shape[0], -1) if value.dim() > 1 else value.view(-1, 1)
        rows = v2.shape[0]
        nb = value.numel() * value.element_size()
        row_bytes = nb // rows
        raw = v2.view(torch.uint8).view(-1)
        self.n += 1
        n, rank, c, C = self.n, self.rank, self.c, self.chunks
        bounds = [rows * j // WORLD for j in range(WORLD + 1)]
        if self.streams is None:
            self.streams = (torch.cuda.Stream(), torch.cuda.Stream())
        d2h, h2d = self.streams
        cur = torch.cuda.current_stream()
        # every rank finished call n-1 (its reads of my slots/sums are complete) before I overwrite them
        self._spin(lambda: all(c[r] >= n - 1 for r in range(WORLD)), 'done n-1')

        def sub(j, k):   # byte range [a, b) of sub-chunk k of row slice j (row-aligned)
            lo, hi = bounds[j], bounds[j + 1]
            r0 = lo + (hi - lo) * k // C
            r1 = lo + (hi - lo) * (k + 1) // C
            return r0 * row_bytes, r1 * row_bytes

        # phase 1: D2H the slices peers need, sub-chunk by sub-chunk, round-robin over peers; publish each sub-chunk
        d2h.wait_stream(cur)
        pend = []
        for k in range(C):
            for step in range(1, WORLD):
                j = (rank + step) % WORLD
                a, b = sub(j, k)
                if b > a:
                    with torch.cuda.stream(d2h):
                        self._slot(0, rank, a, b).copy_(raw[a:b], non_blocking=True)
                ev = torch.cuda.Event(); ev.record(d2h)
                pend.append((j, ev))
        published = {j: 0 for j in range(WORLD) if j != rank}
        # phase 1b (overlapped): H2D the peers' copies of MY slice as their sub-chunks are published
        lo, hi = bounds[rank], bounds[rank + 1]
        part = torch.empty((WORLD, (hi - lo) * row_bytes), dtype=torch.uint8, device=value.device)
        h2d.wait_stream(cur)
        with torch.cuda.stream(h2d):
            part[rank].copy_(raw[lo * row_bytes:hi * row_bytes])
        got = {p: 0 for p in range(WORLD) if p != rank}
        base = lo * row_bytes
        while pend or any(got[p] < C for p in got):
            progressed = False
            while pend and pend[0][1].query():
                j, _ = pend.pop(0)
                published[j] += 1
                c[self._chunk_idx(j, rank)] = n * 64 + published[j]
                progressed = True
            for p in got:
                avail = int(c[self._chunk_idx(rank, p)]) - n * 64
                while got[p] < C and got[p] < avail:
                    a, b = sub(rank, got[p])
                    if b > a:
                        with torch.cuda.stream(h2d):
                            part[p][a - base:b - base].copy_(self._slot(0, p, a, b), non_blocking=True)
                    got[p] += 1
                    progressed = True
            if not progressed:
                self._spin(lambda: (pend and pend[0][1].query()) or any(
                    got[p] < C and int(c[self._chunk_idx(rank, p)]) - n * 64 > got[p] for p in got), 'slice chunks')
        cur.wait_stream(h2d); cur.wait_stream(d2h)
        # phase 2: canonical ordered sum of my slice
        pv = part.view(WORLD, -1).view(value.dtype) if (hi - lo) else None
        out = torch.empty_like(v2)
        out_raw = out.view(torch.uint8).view(-1)
        if hi > lo:
            mine = pv[0].clone()
            for j in range(1, WORLD):
                mine.add_(pv[j])
            mine_raw = mine.view(torch.uint8)
            out_raw[lo * row_bytes:hi * row_bytes].copy_(mine_raw)
            with torch.cuda.stream(d2h):
                d2h.wait_stream(cur)
                self._slot(1, rank, lo * row_bytes, hi * row_bytes).copy_(mine_raw, non_blocking=True)
            ev = torch.cuda.Event(); ev.record(d2h); ev.synchronize()
        c[self._sumrdy_idx(rank)] = n
        # phase 3: H2D the peers' summed slices as they appear
        waiting = [p for p in range(WORLD) if p != rank]
        h2d.wait_stream(cur)
        while waiting:
            for p in list(waiting):
                if c[self._sumrdy_idx(p)] >= n:
                    a, b = bounds[p] * row_bytes, bounds[p + 1] * row_bytes
                    if b > a:
                        with torch.cuda.stream(h2d):
                            out_raw[a:b].copy_(self._slot(1, p, a, b), non_blocking=True)
                    waiting.remove(p)
            if waiting:
                self._spin(lambda: any(c[self._sumrdy_idx(p)] >= n for p in waiting), 'summed slices')
        ev = torch.cuda.Event(); ev.record(h2d); ev.synchronize()   # my reads of peers' slots are complete
        cur.wait_stream(h2d)
        c[rank] = n
        return out.view(shape)


def maybe_reduce(group, value):
    """Return the reduced tensor, or None to fall back to the caller's path."""
    import torch
    if os.environ.get('DSV4_KP_DMA_AR_RS') != '1' or torch.cuda.is_current_stream_capturing():
        return None
    nb = value.numel() * value.element_size()
    if (nb < int(os.environ.get('DSV4_KP_DMA_RS_MIN', str(1 << 20))) or group.world_size != WORLD or not value.is_cuda
            or value.dtype not in (torch.bfloat16, torch.float32) or value.dim() == 0 or value.shape[0] < WORLD):
        return None
    slot = int(os.environ.get('DSV4_KP_DMA_RS_SLOT_MIB', '64')) << 20
    if nb > slot:
        return None
    if _S['ex'] is None:
        _S['ex'] = RsExchange(group.rank_in_group, slot)
    _S['calls'] += 1
    return _S['ex'].reduce(value)
