"""V4.1 Engram IQ4_NL table read from NVMe on demand (arm-only, DSV4_KP_ENGRAM_NVME=1 together with DSV4_KP_ENGRAM_IQ4=<gguf>).

Why: kp_v41_engram_iq4 pins each rank's vocab slice of the 110 GB IQ4_NL table in host RAM (27.6 GB/rank). This backend never
pins the table: each lookup copies the hash ids to the host (one small D2H per Engram layer per step, in an eager break so it
also works under PIECEWISE graphs), reads only the owned, distinct rows with pread on a thread pool (OS page cache = elastic
row cache, NVMe for misses; cilla-style), packs them into a small pinned compact table and runs the UNCHANGED kp_iq.engram_iq4
kernel on it with remapped ids (non-owned -> -1 -> zero rows, exactly as before). Same bytes + same kernel -> bitwise identical
output to the pinned backend.
Env: DSV4_KP_ENGRAM_NVME=1, DSV4_KP_ENGRAM_IQ4=<gguf on NVMe>, DSV4_KP_ENGRAM_NVME_THREADS (16), DSV4_KP_ENGRAM_NVME_CAP_ROWS
(max distinct rows per lookup, default 262144 = 36 MiB pinned), DSV4_KP_ENGRAM_NVME_CHECK (first N lookups re-read rows with
plain file reads and compare bytes, default 4).
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

RB = 144
BATCH = os.environ.get('DSV4_KP_ENGRAM_NVME_BATCH') == '1'
# DEFER (12-13, prefill only): the batch lookup copies the step's hashes D2H (pinned, async) and hands planning + preads of
# every table to a host thread instead of draining the GPU before layer 0; each table's (unchanged) H2D + engram kernel is
# issued when its consuming layer asks for the rows (Engram._ready_rows: layer 1 overlaps layer 0, layer 14 overlaps 1..13).
DEFER = BATCH and os.environ.get('DSV4_KP_ENGRAM_NVME_DEFER') == '1'
DEFER_MIN = int(os.environ.get('DSV4_KP_ENGRAM_NVME_DEFER_MIN', '256'))
DEFER_TABLES = int(os.environ.get('DSV4_KP_ENGRAM_NVME_DEFER_TABLES', '2'))
_ST = {'pool': None, 'fd': None, 'lookups': 0, 'rows': 0, 'ms': 0.0, 'check': int(os.environ.get('DSV4_KP_ENGRAM_NVME_CHECK', '4')),
       'bcheck': int(os.environ.get('DSV4_KP_ENGRAM_NVME_BATCH_CHECK', '16')), 'dcheck': int(os.environ.get('DSV4_KP_ENGRAM_NVME_DEFER_CHECK', '8')),
       'pending': {}, 'pf': None}


def _log(m):
    sys.stderr.write('[kp-v41-engram-nvme] %s\n' % m); sys.stderr.flush()


def _pool():
    if _ST['pool'] is None:
        _ST['pool'] = ThreadPoolExecutor(int(os.environ.get('DSV4_KP_ENGRAM_NVME_THREADS', '16')))
        _ST['fd'] = os.open(os.environ['DSV4_KP_ENGRAM_IQ4'], os.O_RDONLY)
    return _ST['pool']


def _read_rows(file_rows, dst):
    """file_rows: sorted unique int64 absolute row numbers in the GGUF tensor; dst: uint8 numpy [n, RB] (pinned)."""
    fd, n = _ST['fd'], len(file_rows)
    if n == 0:
        return
    # coalesce runs of adjacent rows into one pread each
    brk = np.flatnonzero(np.diff(file_rows) != 1) + 1
    starts = np.concatenate(([0], brk)); ends = np.concatenate((brk, [n]))
    base = _ST['base_off']
    flat = dst.reshape(-1)

    def job(rng):
        for s, e in rng:
            want = (e - s) * RB
            buf = os.pread(fd, want, base + int(file_rows[s]) * RB)
            if len(buf) != want:
                raise RuntimeError('engram-nvme short read')
            flat[s * RB:e * RB] = np.frombuffer(buf, dtype=np.uint8)
    runs = list(zip(starts.tolist(), ends.tolist()))
    nth = _ST['pool']._max_workers
    if len(runs) < 64:
        job(runs)
    else:
        k = (len(runs) + nth - 1) // nth
        list(_ST['pool'].map(job, [runs[i:i + k] for i in range(0, len(runs), k)]))


def _runs(file_rows, dst):
    """-> [(file_offset, nbytes, flat_dst, dst_byte_off)] coalesced runs (same coalescing as _read_rows)."""
    n = len(file_rows)
    if n == 0:
        return []
    brk = np.flatnonzero(np.diff(file_rows) != 1) + 1
    starts = np.concatenate(([0], brk)); ends = np.concatenate((brk, [n]))
    flat = dst.reshape(-1)
    base = _ST['base_off']
    return [(base + int(file_rows[s]) * RB, (e - s) * RB, flat, s * RB) for s, e in zip(starts.tolist(), ends.tolist())]


def _do_runs(chunk):
    fd = _ST['fd']
    for off, want, flat, d in chunk:
        buf = os.pread(fd, want, off)
        if len(buf) != want:
            raise RuntimeError('engram-nvme short read')
        flat[d:d + want] = np.frombuffer(buf, dtype=np.uint8)


def _defer_job(host, ev, tabs, futs):
    """host thread: wait for the hash D2H, then per table (layer order) plan + read its rows (same plan / coalesced runs as the
    batch path) and resolve that table's future, so layer 1 only waits for its own table."""
    try:
        t0 = time.time()
        ev.synchronize()
        t1 = time.time()
        allids = host.numpy().astype(np.int64)
        par = int(os.environ.get('DSV4_KP_ENGRAM_NVME_PAR', '0') or 0)
        for m, kk in sorted(tabs, key=lambda t: t[1]):
            ts = time.time()
            mhs, mlh, mth = int(m.head_start), int(m.part_n_hash_cols), int(m.n_hash_cols)
            ids = allids[:, kk, mhs:min(mhs + mlh, mth)]
            uniq, remap = _ST['plan'](m._kp_nvme, ids)
            n = len(uniq)
            if par > 0:
                runs = _runs(uniq + m._kp_nvme['base'], m._kp_compact[0][:n].numpy())
                if runs:
                    k = (len(runs) + par - 1) // par
                    list(_ST['pool'].map(_do_runs, [runs[i:i + k] for i in range(0, len(runs), k)]))
            else:
                _read_rows(uniq + m._kp_nvme['base'], m._kp_compact[0][:n].numpy())
            futs[id(m)].set_result((n, remap, ids, (t1 - t0) * 1e3, (time.time() - ts) * 1e3))
    except BaseException as e:
        for f in futs.values():
            if not f.done():
                f.set_exception(e)
        raise


def _drain_pf():
    """finish any in-flight host job before a synchronous lookup rewrites a compact table (unconsumed entries are dropped)."""
    pf = _ST.get('pf')
    if pf is not None and not pf.get('done'):
        pf['job'].result(); pf['done'] = True
        _ST['pending'].clear()


def _consume(eng_tokens):
    p = _ST['pending'].pop(id(eng_tokens), None)
    if p is None:
        return
    pf, m, out, indices = p
    tw = time.time()
    n, remap, ids, ev_ms, rd_ms = pf['futs'][id(m)].result()
    wait_ms = (time.time() - tw) * 1e3
    if _ST['dcheck'] > 0:
        _ST['dcheck'] -= 1
        hs, lh, th = int(m.head_start), int(m.part_n_hash_cols), int(m.n_hash_cols)
        own = indices[:, hs:min(hs + lh, th)].to(torch.int64).cpu().numpy()
        ok = np.array_equal(own, ids)
        _log('defer check: host-thread ids == own ids (T %d, rows %d) -> %s' % (own.shape[0], n, 'OK' if ok else 'MISMATCH'))
        if not ok:
            raise RuntimeError('engram-nvme defer: ids differ')
    _ST['finish'](m, pf['T'], n, remap, out, indices.device)
    if not _ST['pending']:
        pf['done'] = True
    _ST['d_used'] = _ST.get('d_used', 0) + 1
    _ST['d_wait'] = _ST.get('d_wait', 0.0) + wait_ms
    if _ST['d_used'] in (1, 2, 10, 100, 1000) or _ST['d_used'] % 2000 == 0:
        _log('defer: %d table lookups; last T %d table rows %d: host event wait %.1f ms, plan+read %.1f ms, main-thread wait %.1f ms (avg %.1f)' % (
            _ST['d_used'], pf['T'], n, ev_ms, rd_ms, wait_ms, _ST['d_wait'] / _ST['d_used']))


def install(ne, ce, tensor_fn, layer_off):
    """Called by kp_v41_engram_iq4.install when DSV4_KP_ENGRAM_NVME=1: replaces its pinned _allocate_weights / lookup."""
    from vllm.compilation.breakable_cudagraph import eager_break_during_capture
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
    cap = int(os.environ.get('DSV4_KP_ENGRAM_NVME_CAP_ROWS', '262144'))
    path, off, nrows = tensor_fn()
    _ST['base_off'] = off
    _pool()

    def _allocate_weights(self):
        base = layer_off[self.num_embeddings]
        lo, hi = int(self.vocab_start_idx), int(min(self.vocab_end_idx, self.num_embeddings))
        self._kp_nvme = dict(base=base, lo=lo, hi=hi)
        if BATCH:                                        # own compact table per Engram layer (stash for the batched read)
            host = torch.empty(cap, RB, dtype=torch.uint8, device='cpu').pin_memory()
            self._kp_compact = (host, get_accelerator_view_from_cpu_tensor(host))
            _log('batch mode: own compact table %.1f MiB pinned' % (cap * RB / 2**20))
        if '_compact' not in _ST:
            host = torch.empty(cap, RB, dtype=torch.uint8, device='cpu').pin_memory()
            ids_h = torch.empty(1 << 20, dtype=torch.int32, device='cpu').pin_memory()
            _ST['_compact'] = (host, get_accelerator_view_from_cpu_tensor(host), ids_h)
            _log('compact table %d rows (%.1f MiB pinned), %d threads, file %s' % (cap, cap * RB / 2**20, _ST['pool']._max_workers, path))
        _log('layer table %d rows [%d,%d) (+%d): read on demand from NVMe, nothing pinned' % (self.num_embeddings, lo, hi, base))
        return (torch.zeros(1, self.dim, dtype=torch.float8_e4m3fn, device='cpu'),
                torch.zeros(1, self.dim // self.block_size, dtype=torch.uint8, device='cpu'))
    ne.ParallelEngramEmbedding._allocate_weights = _allocate_weights
    base_lookup = ce.ParallelEngramEmbedding.lookup

    @eager_break_during_capture
    def _nvme_lookup(self, indices, out):
        if BATCH:
            return _batch_lookup(self, indices, out)
        meta = self._kp_nvme
        t0 = time.time()
        hs, lh, th = int(self.head_start), int(self.part_n_hash_cols), int(self.n_hash_cols)
        sub = indices[:, hs:min(hs + lh, th)]
        ids = sub.to(torch.int64).cpu().numpy()                 # small D2H (T x local heads), syncs the stream
        t1 = time.time()
        lo, hi = meta['lo'], meta['hi']
        owned = (ids >= lo) & (ids < hi)
        uniq, inv = np.unique(ids[owned], return_inverse=True)
        n = len(uniq)
        if n > cap:
            raise RuntimeError('engram-nvme: %d distinct rows > cap %d (raise DSV4_KP_ENGRAM_NVME_CAP_ROWS)' % (n, cap))
        host, dev_view, _ = _ST['_compact']
        dst = host[:n].numpy()
        _read_rows(uniq + meta['base'], dst)          # absolute GGUF row = layer base + vocab id
        t2 = time.time()
        if _ST['check'] > 0 and n:
            _ST['check'] -= 1
            import mmap
            fd = os.open(os.environ['DSV4_KP_ENGRAM_IQ4'], os.O_RDONLY)
            pick = np.unique(np.linspace(0, n - 1, min(n, 32)).astype(np.int64))
            ok = all(os.pread(fd, RB, _ST['base_off'] + int(meta['base'] + uniq[p]) * RB) == bytes(dst[p]) for p in pick)
            os.close(fd)
            _log('check: %d rows of %d -> %s' % (len(pick), n, 'BYTES OK' if ok else 'MISMATCH'))
            if not ok:
                raise RuntimeError('engram-nvme row bytes differ')
        remap = np.full(ids.shape, -1, dtype=np.int32)
        remap[owned] = inv.astype(np.int32)
        full = torch.full((indices.shape[0], th), -1, dtype=torch.int32, device='cpu')
        full[:, hs:hs + remap.shape[1]] = torch.from_numpy(remap)
        ids_dev = full.to(indices.device, non_blocking=False)
        torch.ops.kp_iq.engram_iq4(ids_dev, dev_view[:max(n, 1)], out, 0, n, hs, lh, th)
        torch.cuda.current_stream().synchronize()               # compact table reused by the next lookup
        _ST['lookups'] += 1; _ST['rows'] += n; _ST['ms'] += (time.time() - t0) * 1e3
        # split (lab, 12-10): wait = D2H sync (waits for the step's earlier GPU work), read = pread rows, rest = remap+H2D+kernel+sync
        if indices.shape[0] <= 16:
            _ST['dn'] = _ST.get('dn', 0) + 1; _ST['drows'] = _ST.get('drows', 0) + n
            _ST['dwait'] = _ST.get('dwait', 0.0) + (t1 - t0) * 1e3; _ST['dread'] = _ST.get('dread', 0.0) + (t2 - t1) * 1e3
            _ST['drest'] = _ST.get('drest', 0.0) + (time.time() - t2) * 1e3
        if _ST['lookups'] in (1, 10, 100, 1000) or _ST['lookups'] % 5000 == 0:
            _log('lookups %d rows/lookup %.1f host ms/lookup %.2f' % (_ST['lookups'], _ST['rows'] / _ST['lookups'], _ST['ms'] / _ST['lookups']))
            dn = max(_ST.get('dn', 0), 1)
            _log('decode lookups %d: rows %.1f, ms/lookup wait %.3f read %.3f rest %.3f' % (_ST.get('dn', 0), _ST.get('drows', 0) / dn,
                 _ST.get('dwait', 0.0) / dn, _ST.get('dread', 0.0) / dn, _ST.get('drest', 0.0) / dn))


    def _plan(m, ids):
        lo, hi = m['lo'], m['hi']
        owned = (ids >= lo) & (ids < hi)
        uniq, inv = np.unique(ids[owned], return_inverse=True)
        if len(uniq) > cap:
            raise RuntimeError('engram-nvme: %d distinct rows > cap %d (raise DSV4_KP_ENGRAM_NVME_CAP_ROWS)' % (len(uniq), cap))
        remap = np.full(ids.shape, -1, dtype=np.int32)
        remap[owned] = inv.astype(np.int32)
        return uniq, remap

    def _finish(self, T, n, remap, out, dev):
        hs, lh, th = int(self.head_start), int(self.part_n_hash_cols), int(self.n_hash_cols)
        full = torch.full((T, th), -1, dtype=torch.int32, device='cpu')
        full[:, hs:hs + remap.shape[1]] = torch.from_numpy(remap)
        ids_dev = full.to(dev, non_blocking=False)
        torch.ops.kp_iq.engram_iq4(ids_dev, self._kp_compact[1][:max(n, 1)], out, 0, n, hs, lh, th)
        # no trailing synchronize: each table owns its compact buffer, and the next step's first lookup D2H-syncs this
        # stream (whose queue holds this kernel) before any host buffer is rewritten.

    def _batch_lookup(self, indices, out):
        """DSV4_KP_ENGRAM_NVME_BATCH=1 (12-10): the first Engram table of a step copies the hash columns of ALL tables to the
        host in one D2H (indices is a column view of the step's gathered [T, layers, cols] hashes), reads every table's rows
        in one parallel pass, finishes its own kernel and stashes the others; later tables of the same step only do H2D +
        kernel. One GPU drain per step instead of two, no trailing syncs. Same rows, same remap, same kernel -> bitwise."""
        t0 = time.time()
        hs, lh, th = int(self.head_start), int(self.part_n_hash_cols), int(self.n_hash_cols)
        T = indices.shape[0]
        k = None; rows = None
        cols = indices.shape[1] if indices.dim() == 2 else 0
        if cols and indices.stride(1) == 1 and indices.stride(0) % cols == 0 and indices.stride(0) // cols >= 2:
            # indices = hashes[:, k] of a contiguous [*, L, cols] tensor: rebuild the step's [T, L, cols] view on the same storage
            L = indices.stride(0) // cols
            k = (indices.storage_offset() % indices.stride(0)) // cols
            rows = torch.as_strided(indices, (T, L, cols), (indices.stride(0), cols, 1), indices.storage_offset() - k * cols)
        reg = _ST.setdefault('btabs', [])
        if k is not None and all(r[0] is not self for r in reg):
            reg.append((self, k)); _log('batch: table %d registered as layer-hash column %d' % (len(reg) - 1, k))
        if DEFER:
            pf = _ST.get('pf')
            if (k is not None and T >= DEFER_MIN and not torch.cuda.is_current_stream_capturing()):
                if (pf is not None and not pf.get('done') and pf['ptr'] == rows.data_ptr() and pf['T'] == T
                        and id(self) in pf['tabs'] and id(self) not in _ST['pending'] and id(self) not in pf['used']):
                    pf['used'].add(id(self)); _ST['pending'][id(self)] = (pf, self, out, indices)
                    return
                if len(reg) >= DEFER_TABLES:
                    _drain_pf()
                    host = torch.empty(tuple(rows.shape), dtype=rows.dtype, device='cpu', pin_memory=True)
                    host.copy_(rows, non_blocking=True)
                    ev = torch.cuda.Event(); ev.record()
                    tabs = list(reg)
                    from concurrent.futures import Future
                    futs = {id(m): Future() for m, _ in tabs}
                    pf = dict(ptr=rows.data_ptr(), T=T, tabs=set(futs), used={id(self)}, futs=futs,
                              job=_ST['dpool'].submit(_defer_job, host, ev, tabs, futs))
                    _ST['pf'] = pf
                    _ST['pending'][id(self)] = (pf, self, out, indices)
                    return
            _drain_pf()
        st = _ST.get('stash', {}).pop(id(self), None)
        if st is not None and k is not None and st[0] == rows.data_ptr() and st[1] == T and st[2] == k:
            n, remap = st[3], st[4]
            if _ST['bcheck'] > 0:
                _ST['bcheck'] -= 1
                own = indices[:, hs:min(hs + lh, th)].to(torch.int64).cpu().numpy()
                ok = np.array_equal(own, st[5]) if (len(st) > 5 and st[5] is not None) else True
                _log('batch check: stashed ids == own ids -> %s' % ('OK' if ok else 'MISMATCH'))
                if not ok:
                    raise RuntimeError('engram-nvme batch: stashed ids differ')
            _finish(self, T, n, remap, out, indices.device)
            _ST['b_stashed'] = _ST.get('b_stashed', 0) + 1
            return
        # fresh: this table (+ every other registered table of the same gathered hashes)
        others = [(m, kk) for m, kk in reg if m is not self] if k is not None else []
        if others:
            allids = rows.to(torch.int64).cpu().numpy()                      # [T, layers, cols]: one drain per step
            mine = allids[:, k, hs:min(hs + lh, th)]
        else:
            mine = indices[:, hs:min(hs + lh, th)].to(torch.int64).cpu().numpy()
        t1 = time.time()
        jobs = [(self, mine, None)]
        for m, kk in others:
            mhs, mlh, mth = int(m.head_start), int(m.part_n_hash_cols), int(m.n_hash_cols)
            jobs.append((m, allids[:, kk, mhs:min(mhs + mlh, mth)], kk))
        res = []
        par = int(os.environ.get('DSV4_KP_ENGRAM_NVME_PAR', '0') or 0)
        allruns = []
        for m, ids, kk in jobs:
            uniq, remap = _plan(m._kp_nvme, ids)
            n = len(uniq)
            if par > 0:
                allruns.extend(_runs(uniq + m._kp_nvme['base'], m._kp_compact[0][:n].numpy()))
            else:
                _read_rows(uniq + m._kp_nvme['base'], m._kp_compact[0][:n].numpy())
            res.append((m, ids, kk, n, remap))
        if allruns:
            # PAR (12-12): every table's coalesced runs submitted together at queue depth `par`, one wait -> same bytes, same
            # destinations (exact); overlaps NVMe latency instead of ~24 serial preads per table.
            k = (len(allruns) + par - 1) // par
            list(_ST['pool'].map(_do_runs, [allruns[i:i + k] for i in range(0, len(allruns), k)]))
        t2 = time.time()
        stash = _ST.setdefault('stash', {})
        for m, ids, kk, n, remap in res[1:]:
            stash[id(m)] = (rows.data_ptr(), T, kk, n, remap, ids if _ST['bcheck'] > 0 else None)
            if _ST['bcheck'] <= 0:
                stash[id(m)] = stash[id(m)][:5]
        _, _, _, n, remap = res[0]
        _finish(self, T, n, remap, out, indices.device)
        _ST['lookups'] += 1; _ST['rows'] += sum(r[3] for r in res); _ST['ms'] += (time.time() - t0) * 1e3
        if T <= 16:
            _ST['dn'] = _ST.get('dn', 0) + 1; _ST['drows'] = _ST.get('drows', 0) + sum(r[3] for r in res)
            _ST['dwait'] = _ST.get('dwait', 0.0) + (t1 - t0) * 1e3; _ST['dread'] = _ST.get('dread', 0.0) + (t2 - t1) * 1e3
            _ST['drest'] = _ST.get('drest', 0.0) + (time.time() - t2) * 1e3
        if _ST['lookups'] in (1, 10, 100, 1000) or _ST['lookups'] % 5000 == 0:
            dn = max(_ST.get('dn', 0), 1)
            _log('batch: fresh lookups %d (tables/lookup %d), stashed %d; decode fresh %d: rows %.1f, ms wait %.3f read %.3f rest %.3f' % (
                _ST['lookups'], len(res), _ST.get('b_stashed', 0), _ST.get('dn', 0), _ST.get('drows', 0) / dn,
                _ST.get('dwait', 0.0) / dn, _ST.get('dread', 0.0) / dn, _ST.get('drest', 0.0) / dn))

    def lookup(self, indices, out, background=False):
        if getattr(self, '_kp_nvme', None) is None:
            return base_lookup(self, indices, out, background)
        if indices.shape[0] == 0:
            return
        _nvme_lookup(self, indices, out)
    ne.ParallelEngramEmbedding.lookup = lookup
    _ST['plan'] = _plan; _ST['finish'] = _finish
    if DEFER:
        from concurrent.futures import ThreadPoolExecutor as _TPE
        _ST['dpool'] = _TPE(1)
        orig_ready = ce.Engram._ready_rows

        def _ready_rows(self, num_tokens):
            if _ST['pending']:
                _consume(self.embed_tokens)
            return orig_ready(self, num_tokens)
        ce.Engram._ready_rows = _ready_rows
        _log('defer mode: prefill (T >= %d) host reads overlap layers before each Engram layer' % DEFER_MIN)
    _log('installed (NVMe on-demand rows, %s)' % path)
