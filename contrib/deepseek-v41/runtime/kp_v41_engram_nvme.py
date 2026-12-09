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
_ST = {'pool': None, 'fd': None, 'lookups': 0, 'rows': 0, 'ms': 0.0, 'check': int(os.environ.get('DSV4_KP_ENGRAM_NVME_CHECK', '4'))}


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
        meta = self._kp_nvme
        t0 = time.time()
        hs, lh, th = int(self.head_start), int(self.part_n_hash_cols), int(self.n_hash_cols)
        sub = indices[:, hs:min(hs + lh, th)]
        ids = sub.to(torch.int64).cpu().numpy()                 # small D2H (T x local heads), syncs the stream
        lo, hi = meta['lo'], meta['hi']
        owned = (ids >= lo) & (ids < hi)
        uniq, inv = np.unique(ids[owned], return_inverse=True)
        n = len(uniq)
        if n > cap:
            raise RuntimeError('engram-nvme: %d distinct rows > cap %d (raise DSV4_KP_ENGRAM_NVME_CAP_ROWS)' % (n, cap))
        host, dev_view, _ = _ST['_compact']
        dst = host[:n].numpy()
        _read_rows(uniq + meta['base'], dst)          # absolute GGUF row = layer base + vocab id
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
        if _ST['lookups'] in (1, 10, 100, 1000) or _ST['lookups'] % 5000 == 0:
            _log('lookups %d rows/lookup %.1f host ms/lookup %.2f' % (_ST['lookups'], _ST['rows'] / _ST['lookups'], _ST['ms'] / _ST['lookups']))

    def lookup(self, indices, out, background=False):
        if getattr(self, '_kp_nvme', None) is None:
            return base_lookup(self, indices, out, background)
        if indices.shape[0] == 0:
            return
        _nvme_lookup(self, indices, out)
    ne.ParallelEngramEmbedding.lookup = lookup
    _log('installed (NVMe on-demand rows, %s)' % path)
