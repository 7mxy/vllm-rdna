"""Exact per-route expert-output exchange for dynamic expert balancing (DSV4_KP_IQ_XCHG=1, prefill / eager only).

Why: with a per-rank partial sum (sum over the routes this rank computed, then a TP all-reduce over ranks) the floating-point
grouping of a token's expert outputs depends on which rank computed which expert, so moving experts between ranks changes bits.
Here every rank publishes its computed per-route down rows (bf16, already rounded exactly as the reference path rounds them) and
their route indices, gathers the peers' rows, and forms every token's sum over its top-k routes in fixed k order locally. The result
is identical for ANY expert->rank assignment (static EP or dynamically balanced). Rank 0 returns the routed sum; the other ranks
return zeros, so the caller's existing post-MoE all-reduce (which also sums the TP-sharded shared experts) adds exact zeros.

Transport: pinned host shm slots (like kp_v41_dmaar): D2H own rows + idx, ready flag, wait peers, H2D peers' rows, scatter.
Slots double-buffered by call parity; a slot is rewritten only after every peer reported reading it."""
import mmap, os, sys, time
import numpy as np
import torch

WORLD = 4
HDR = 4096
_S = {'ex': None, 'calls': 0, 'checked': 0}


def _log(m):
    sys.stderr.write('[kp-v41-xchg] %s\n' % m); sys.stderr.flush()


class RouteExchange:
    def __init__(self, rank, cap_rows, hidden):
        key = os.environ.get('KP_A2A_KEY') or str(os.getppid())
        self.path = '/dev/shm/kp-v41-xchg-%s' % key
        self.rank, self.cap, self.H = rank, cap_rows, hidden
        self.slot = 64 + cap_rows * 4 + cap_rows * hidden * 2          # n (int64, padded) | idx int32[cap] | rows bf16[cap, H]
        self.slot = (self.slot + 4095) // 4096 * 4096
        size = HDR + 2 * WORLD * self.slot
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
                if time.time() - t0 > float(os.environ.get('DSV4_KP_XCHG_CREATE_TIMEOUT_S', '1200')):   # rank0 may reach its 1st call late (profiling)
                    raise RuntimeError('xchg: segment not created')
                time.sleep(0.05)
        self.mm = mmap.mmap(fd, size); os.close(fd)
        self.host = torch.frombuffer(self.mm, dtype=torch.uint8)
        rc = torch.cuda.cudart().cudaHostRegister(self.host.data_ptr(), size, 0)
        if int(rc) != 0:
            raise RuntimeError('xchg: hostRegister failed rc=%s' % rc)
        self.flags = np.frombuffer(self.mm, dtype=np.int64, count=2 * WORLD)   # ready[0..3], done[4..7]
        self.n = 0
        self.timeout = float(os.environ.get('DSV4_KP_XCHG_TIMEOUT_S', '300'))
        _log('rank%d up: %s cap %d rows x %d, slot %d MiB' % (rank, self.path, cap_rows, hidden, self.slot >> 20))

    def _base(self, parity, r):
        return HDR + (parity * WORLD + r) * self.slot

    def _wait(self, idx, target):
        t0 = time.time()
        while self.flags[idx] < target:
            if time.time() - t0 > (self.timeout if self.n > 2 else max(self.timeout, 1500.0)):   # first calls: peers may still be mapping pools (KFD stalls up to ~750 s seen)
                raise RuntimeError('xchg: timeout waiting flag %d >= %d (have %d)' % (idx, target, int(self.flags[idx])))

    def gather(self, rows, idx, n_total, *, root_only=False):
        """Publish local routes, then assemble them on every rank or on rank zero."""
        self.n += 1; n = self.n; par = n % 2
        k = rows.shape[0]
        if k > self.cap or n_total > self.cap * WORLD:
            raise RuntimeError('xchg: %d rows > cap %d' % (k, self.cap))
        cur = torch.cuda.current_stream()
        for j in range(WORLD):
            self._wait(WORLD + j, n - 2)
        b = self._base(par, self.rank)
        hdr = np.frombuffer(self.mm, dtype=np.int64, offset=b, count=1)
        if k:
            self.host[b + 64:b + 64 + 4 * k].copy_(idx.to(torch.int32).contiguous().view(torch.uint8), non_blocking=True)
            self.host[b + 64 + 4 * self.cap:b + 64 + 4 * self.cap + 2 * k * self.H].copy_(rows.contiguous().view(-1).view(torch.uint8), non_blocking=True)
        cur.synchronize()
        hdr[0] = k
        self.flags[self.rank] = n
        out = None
        if not root_only or self.rank == 0:
            out = torch.empty(n_total, self.H, dtype=torch.bfloat16, device=rows.device)
        seen = k
        if out is not None and k:
            out.index_copy_(0, idx.long(), rows)
        for j in range(WORLD):
            if j == self.rank:
                continue
            self._wait(j, n)
            bj = self._base(par, j)
            kj = int(np.frombuffer(self.mm, dtype=np.int64, offset=bj, count=1)[0])
            if out is not None and kj:
                ij = torch.empty(kj, dtype=torch.int32, device=rows.device)
                ij.view(torch.uint8).copy_(self.host[bj + 64:bj + 64 + 4 * kj], non_blocking=True)
                rj = torch.empty(kj, self.H, dtype=torch.bfloat16, device=rows.device)
                rj.view(-1).view(torch.uint8).copy_(self.host[bj + 64 + 4 * self.cap:bj + 64 + 4 * self.cap + 2 * kj * self.H], non_blocking=True)
                out.index_copy_(0, ij.long(), rj)
            seen += kj
        cur.synchronize()
        self.flags[WORLD + self.rank] = n
        if seen != n_total:
            try:    # diagnostics: dump this rank's route positions + per-peer counts for offline analysis
                d = os.environ.get('DSV4_KP_XCHG_DUMP_DIR', '/tmp/kp-xchg-dump'); os.makedirs(d, exist_ok=True)
                ks = [int(np.frombuffer(self.mm, dtype=np.int64, offset=self._base(par, j), count=1)[0]) for j in range(WORLD)]
                torch.save({'rank': self.rank, 'call': n, 'n_total': n_total, 'k_per_rank': ks, 'idx': idx.cpu()},
                           '%s/r%d-call%d.pt' % (d, self.rank, n))
                _log('MISMATCH call %d n_total %d k_per_rank %s (dump %s)' % (n, n_total, ks, d))
            except Exception as e:
                _log('mismatch dump failed: %r' % (e,))
            raise RuntimeError('xchg: routes covered %d != %d' % (seen, n_total))
        return out


def gather_routes(rows, idx, n_total, hidden, *, root_only=False):
    if _S['ex'] is None:
        from kp_v41_iq import _rank
        cap = int(os.environ.get('DSV4_KP_XCHG_CAP_ROWS', '12288'))
        _S['ex'] = RouteExchange(_rank(), max(cap, n_total), hidden)
    _S['calls'] += 1
    return _S['ex'].gather(rows, idx, n_total, root_only=root_only)


def combine_token_slices(rows, idx, output, topk, slice_rows):
    """Bound the route exchange without splitting expert execution."""
    starts = range(0, output.shape[0], slice_rows)
    offsets = None
    if len(starts) > 1 and os.environ.get('DSV4_KP_XCHG_SORT_SLICES') == '1':
        # One host read of the slice lengths replaces a GPU nonzero per slice.
        order = idx.argsort(stable=True)
        sorted_idx = idx.index_select(0, order)
        boundaries = torch.arange(len(starts) + 1, device=idx.device, dtype=idx.dtype)
        boundaries.mul_(slice_rows * topk).clamp_max_(output.shape[0] * topk)
        offsets = torch.searchsorted(sorted_idx, boundaries).tolist()

    for part, start in enumerate(starts):
        dest = output[start:start + slice_rows]
        route_start = start * topk
        route_count = dest.shape[0] * topk
        if offsets is None:
            selected = torch.where((idx >= route_start) & (idx < route_start + route_count))[0]
            positions = idx.index_select(0, selected)
        else:
            subset = slice(offsets[part], offsets[part + 1])
            selected = order[subset]
            positions = sorted_idx[subset]
        full = gather_routes(
            rows.index_select(0, selected), positions - route_start,
            route_count, rows.shape[1], root_only=True,
        )
        if full is not None:
            values = full.view(dest.shape[0], topk, -1)
            if os.environ.get('DSV4_KP_XCHG_SUM_FP32') == '1':
                dest.copy_(values.sum(dim=1, dtype=torch.float32))
            else:
                dest.copy_(values.float().sum(dim=1).to(dest.dtype))
            del values
        del full
