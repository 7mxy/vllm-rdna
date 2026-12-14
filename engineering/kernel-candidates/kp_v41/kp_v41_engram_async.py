"""V4.1 Engram IQ4_NL rows from NVMe, overlapped with compute and graph-capturable (DSV4_KP_ENGRAM_NVME_ASYNC=1,
together with DSV4_KP_ENGRAM_NVME=1 and DSV4_KP_ENGRAM_IQ4=<gguf on NVMe>; needs kp_iq k23 eng_signal/eng_wait).

kp_v41_engram_nvme does each lookup synchronously before layer 0: D2H of the hash ids (drains the GPU), pread, H2D,
kernel, then a full stream synchronize - twice per step (layers 1 and 14), in an eager break. ~5% decode.
Here, per Engram table (one host worker thread each):
  prepare_embeddings (before layer 0, main stream): D2H hash cols -> pinned H; eng_signal: seq += 1, flags.ready = seq.
  worker thread: sees ready, computes owned/unique/remap exactly as kp_v41_engram_nvme, preads the rows into the pinned
      compact table C and the remapped ids into pinned R, then flags.done = seq (x86 stores are ordered; done written last).
  Engram._ready_rows (the consuming layer, 1 or 14, main stream): eng_wait (spin until done >= seq, bounded) then the
      UNCHANGED kp_iq.engram_iq4 on (R, C) into the staged rows.
The host reads overlap layer 0 (+ layers 1..13 for table 14). No host<->GPU synchronisation, no eager break, fixed
addresses -> capturable. Buffers are single: the worker only rewrites C/R for step s+1 after the GPU signalled step s+1,
which in stream order follows step s's consuming kernel. Same bytes + same kernel -> bitwise identical to both other backends.
Env: DSV4_KP_ENGRAM_ASYNC_MAX_T (8192 tokens), DSV4_KP_ENGRAM_NVME_CAP_ROWS (262144), DSV4_KP_ENGRAM_ASYNC_TIMEOUT_S (30),
DSV4_KP_ENGRAM_ASYNC_POLL_US (50), DSV4_KP_ENGRAM_NVME_CHECK (first N lookups byte-check rows, 4).
"""
import os, sys, threading, time
import numpy as np
import torch

RB = 144
_ST = {'tables': [], 'check': int(os.environ.get('DSV4_KP_ENGRAM_NVME_CHECK', '4'))}


def _log(m):
    sys.stderr.write('[kp-v41-engram-async] %s\n' % m); sys.stderr.flush()


def plan_rows(ids, lo, hi):
    """ids int64 [T, lh] -> (uniq sorted owned vocab ids, remap int32 [T, lh] with -1 for non-owned). Same as engram_nvme."""
    owned = (ids >= lo) & (ids < hi)
    uniq, inv = np.unique(ids[owned], return_inverse=True)
    remap = np.full(ids.shape, -1, dtype=np.int32)
    remap[owned] = inv.astype(np.int32)
    return uniq, remap


def read_rows(fd, base_off, file_rows, dst, pool=None):
    """Coalesced preads of sorted unique absolute rows into dst uint8 [n, RB] (as kp_v41_engram_nvme._read_rows)."""
    n = len(file_rows)
    if n == 0:
        return
    brk = np.flatnonzero(np.diff(file_rows) != 1) + 1
    starts = np.concatenate(([0], brk)); ends = np.concatenate((brk, [n]))
    flat = dst.reshape(-1)

    def job(rng):
        for s, e in rng:
            want = (e - s) * RB
            buf = os.pread(fd, want, base_off + int(file_rows[s]) * RB)
            if len(buf) != want:
                raise RuntimeError('engram-async short read')
            flat[s * RB:e * RB] = np.frombuffer(buf, dtype=np.uint8)
    runs = list(zip(starts.tolist(), ends.tolist()))
    if pool is None or len(runs) < 64:
        job(runs)
    else:
        nth = pool._max_workers
        k = (len(runs) + nth - 1) // nth
        list(pool.map(job, [runs[i:i + k] for i in range(0, len(runs), k)]))


class Table:
    """Host side of one Engram table on one rank: pinned H/C/R/flags + a worker thread."""

    def __init__(self, path, base_off, layer_base, lo, hi, hs, lh, th, dev, max_t, cap, pool):
        from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor as uva
        self.path, self.base_off, self.layer_base, self.lo, self.hi = path, base_off, layer_base, lo, hi
        self.hs, self.lh, self.th, self.max_t, self.cap, self.pool = hs, lh, th, max_t, cap, pool
        self.H = torch.empty(max_t, lh, dtype=torch.int32).pin_memory()
        self.C = torch.zeros(cap, RB, dtype=torch.uint8).pin_memory()
        self.R = torch.full((max_t, th), -1, dtype=torch.int32).pin_memory()
        self.F = torch.zeros(16, dtype=torch.int64).pin_memory()
        self.C_dev, self.R_dev, self.F_dev = uva(self.C), uva(self.R), uva(self.F)
        self.seq = torch.zeros(1, dtype=torch.int64, device=dev)
        self.err = torch.zeros(1, dtype=torch.int32, device=dev)
        # 12-10 fix: err is mirrored into pinned host memory by an async D2H after each eng_wait (stream-ordered, capturable)
        # and checked WITHOUT a stream sync. The old err.item() synchronized the stream while holding the GIL: when an
        # eng_wait was still pending, the worker thread (pure Python, needs the GIL) could never finish -> the GPU spun
        # for the whole 30 s budget ('GPU wait timed out', FT50). It also cost a full drain per lookup.
        self.err_h = torch.zeros(1, dtype=torch.int32).pin_memory(); self.err_hn = self.err_h.numpy()
        self.budget = int(float(os.environ.get('DSV4_KP_ENGRAM_ASYNC_TIMEOUT_S', '30')) * 100_000_000)
        self.fd = os.open(path, os.O_RDONLY)
        self.f = self.F.numpy(); self.Hn = self.H.numpy(); self.Cn = self.C.numpy(); self.Rn = self.R.numpy()
        self.stats = dict(lookups=0, rows=0, host_ms=0.0, fail=None)
        self.stop = False
        self.th_ = threading.Thread(target=self._loop, name='kp-engram-async', daemon=True)
        self.th_.start()

    def serve(self, n_seq):
        """Worker body for one handshake (also used by the CPU test)."""
        t0 = time.time()
        T = int(self.f[1])
        if T > self.max_t:
            raise RuntimeError('engram-async: %d tokens > DSV4_KP_ENGRAM_ASYNC_MAX_T %d' % (T, self.max_t))
        ids = self.Hn[:T].astype(np.int64)
        uniq, remap = plan_rows(ids, self.lo, self.hi)
        n = len(uniq)
        if n > self.cap:
            raise RuntimeError('engram-async: %d distinct rows > cap %d' % (n, self.cap))
        read_rows(self.fd, self.base_off, uniq + self.layer_base, self.Cn[:n], self.pool)
        if _ST['check'] > 0 and n:
            _ST['check'] -= 1
            pick = np.unique(np.linspace(0, n - 1, min(n, 32)).astype(np.int64))
            ok = all(os.pread(self.fd, RB, self.base_off + int(self.layer_base + uniq[p]) * RB) == bytes(self.Cn[p]) for p in pick)
            _log('check: %d rows of %d -> %s' % (len(pick), n, 'BYTES OK' if ok else 'MISMATCH'))
            if not ok:
                raise RuntimeError('engram-async row bytes differ')
        self.Rn[:T, self.hs:self.hs + self.lh] = remap
        self.f[8] = n_seq                                    # done (written last; x86 store order)
        st = self.stats; st['lookups'] += 1; st['rows'] += n; st['host_ms'] += (time.time() - t0) * 1e3
        if st['lookups'] in (1, 10, 100, 1000) or st['lookups'] % 5000 == 0:
            _log('rows [%d,%d): lookups %d rows/lookup %.1f host ms/lookup %.2f' % (self.lo, self.hi, st['lookups'],
                                                                                   st['rows'] / st['lookups'], st['host_ms'] / st['lookups']))

    def _loop(self):
        poll = float(os.environ.get('DSV4_KP_ENGRAM_ASYNC_POLL_US', '50')) * 1e-6
        last = 0
        while not self.stop:
            r = int(self.f[0])
            if r > last:
                try:
                    self.serve(r)
                except Exception as e:                     # leave done behind: the GPU wait times out and err is raised
                    self.stats['fail'] = repr(e); _log('worker FAILED: %r' % (e,)); return
                last = r
            else:
                time.sleep(poll)

    def check_err(self):
        if self.stats['fail']:
            raise RuntimeError('engram-async worker failed: ' + self.stats['fail'])
        if int(self.err_hn[0]):
            raise RuntimeError('engram-async: GPU wait timed out (host worker too slow or dead)')


def install(ne, ce, tensor_fn, layer_off):
    """Called from kp_v41_engram_iq4.install when DSV4_KP_ENGRAM_NVME=1 and DSV4_KP_ENGRAM_NVME_ASYNC=1."""
    from concurrent.futures import ThreadPoolExecutor
    cap = int(os.environ.get('DSV4_KP_ENGRAM_NVME_CAP_ROWS', '262144'))
    max_t = int(os.environ.get('DSV4_KP_ENGRAM_ASYNC_MAX_T', '8192'))
    path, off, nrows = tensor_fn()
    pool = ThreadPoolExecutor(int(os.environ.get('DSV4_KP_ENGRAM_NVME_THREADS', '16')))

    def _allocate_weights(self):
        base = layer_off[self.num_embeddings]
        lo, hi = int(self.vocab_start_idx), int(min(self.vocab_end_idx, self.num_embeddings))
        self._kp_async_meta = dict(base=base, lo=lo, hi=hi)
        _log('layer table %d rows [%d,%d) (+%d): async NVMe rows, nothing pinned but %.1f MiB compact' % (
            self.num_embeddings, lo, hi, base, cap * RB / 2**20))
        return (torch.zeros(1, self.dim, dtype=torch.float8_e4m3fn, device='cpu'),
                torch.zeros(1, self.dim // self.block_size, dtype=torch.uint8, device='cpu'))
    ne.ParallelEngramEmbedding._allocate_weights = _allocate_weights
    base_lookup = ce.ParallelEngramEmbedding.lookup

    def _table(self, dev):
        t = getattr(self, '_kp_async', None)
        if t is None:
            m = self._kp_async_meta
            t = Table(path, off, m['base'], m['lo'], m['hi'], int(self.head_start), int(self.part_n_hash_cols),
                      int(self.n_hash_cols), dev, max_t, cap, pool)
            self._kp_async = t
            _ST['tables'].append(t)
        return t

    def lookup(self, indices, out, background=False):
        if getattr(self, '_kp_async_meta', None) is None:
            return base_lookup(self, indices, out, background)
        T = indices.shape[0]
        self._kp_async_pending = None
        if T == 0:
            return
        t = _table(self, indices.device)
        if T > t.max_t:
            raise RuntimeError('engram-async: %d tokens > DSV4_KP_ENGRAM_ASYNC_MAX_T %d' % (T, t.max_t))
        t.check_err()
        hs, lh, th = t.hs, t.lh, t.th
        sub = indices[:, hs:min(hs + lh, th)]
        t.H[:T, :sub.shape[1]].copy_(sub.to(torch.int32), non_blocking=True)   # D2H into pinned (capturable)
        torch.ops.kp_iq.eng_signal(t.seq, t.F_dev, T)
        self._kp_async_pending = (out, T)                 # consumed in Engram._ready_rows (eng_wait + kernel)

    ne.ParallelEngramEmbedding.lookup = lookup
    if ce.ParallelEngramEmbedding is not ne.ParallelEngramEmbedding:
        ce.ParallelEngramEmbedding.lookup = lookup
    orig_ready = ce.Engram._ready_rows

    def _ready_rows(self, num_tokens):
        emb = self.embed_tokens
        pend = getattr(emb, '_kp_async_pending', None)
        if pend is not None:
            out, T = pend
            t = emb._kp_async
            torch.ops.kp_iq.eng_wait(t.seq, t.F_dev, t.budget, t.err)
            t.err_h.copy_(t.err, non_blocking=True)
            torch.ops.kp_iq.engram_iq4(t.R_dev[:T], t.C_dev, out, 0, t.cap, t.hs, t.lh, t.th)
            emb._kp_async_pending = None
        return orig_ready(self, num_tokens)
    ce.Engram._ready_rows = _ready_rows
    si = float(os.environ.get('DSV4_KP_ENGRAM_ASYNC_SWITCH_US', '0') or 0)
    if si > 0:
        sys.setswitchinterval(si * 1e-6)          # worker needs the GIL for its numpy steps; default 5 ms hand-off is slow
    _log('installed (async NVMe rows, overlapped, graph-capturable; %s; no-sync err check; switchinterval %.6f s)' % (path, sys.getswitchinterval()))
