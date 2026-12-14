"""V4.1 Engram page-cache backend (arm-only, DSV4_KP_ENGRAM_PC=1).

Problem: the fork pins every rank's Engram TP slice in host RAM (203 GB total for V4.1 1017), which does not fit
next to ~60 GB of UVA-offloaded experts on a 251 GB host.
Fix: never load/pin the two big tables. Each lookup copies the hash ids to the host, reads exactly the needed fp8
rows + ue8m0 scale rows from the safetensors file via np.memmap (OS page cache, evictable), uploads a compact
[n_owned, 256] fp8 / [n_owned, 8] u8 table, and runs the UNCHANGED triton lookup kernel against it with remapped
ids. Same bytes in, same kernel math -> bitwise identical rows to the pinned path.
Costs: one D2H sync of the ids per Engram layer per step (eager / non-captured regions only, so step-0 runs
enforce-eager first). The nvidia Engram prefetch path wraps the lookup in @eager_break_during_capture, so the
sync stays outside captured graphs; graph mode is the next step.

Env: DSV4_KP_ENGRAM_PC=1, DSV4_KP_ENGRAM_DIR=<assembled model dir> (default: --model dir from VLLM config),
     DSV4_KP_ENGRAM_PC_SELFCHECK=N  first N lookups also re-read rows with plain file reads and compare bytes.
"""
import json
import os
import re
import struct
import sys

import numpy as np
import torch

_TABLE_RE = re.compile(r'engram\.embed(_tokens)?\.(weight|scale|weight_scale|weight_scale_inv)$')
_ST = {'tables': None, 'installed': False, 'selfcheck': int(os.environ.get('DSV4_KP_ENGRAM_PC_SELFCHECK', '4')),
       'lookups': 0, 'rows': 0}


def _log(m):
    sys.stderr.write('[kp-v41-engram-pc] %s\n' % m); sys.stderr.flush()


def _index_tables(model_dir):
    """{num_embeddings: dict(w=(file, offset, rows, cols), s=(...))} from safetensors headers."""
    idx = json.load(open(os.path.join(model_dir, 'model.safetensors.index.json')))['weight_map']
    out = {}
    for name, fn in idx.items():
        m = re.match(r'layers\.(\d+)\.engram\.embed\.(weight|scale)$', name)
        if not m:
            continue
        path = os.path.realpath(os.path.join(model_dir, fn))
        with open(path, 'rb') as f:
            n = struct.unpack('<Q', f.read(8))[0]
            h = json.loads(f.read(n))
        t = h[name]
        a, b = t['data_offsets']
        rows, cols = t['shape']
        assert (b - a) == rows * cols, (name, t)   # 1-byte dtypes (F8_E4M3 / F8_E8M0)
        ent = out.setdefault(rows, {})
        ent['w' if m.group(2) == 'weight' else 's'] = (path, 8 + n + a, rows, cols)
        ent['layer'] = int(m.group(1))
    return out


import time
from concurrent.futures import ThreadPoolExecutor
_T = {'n': 0, 'sync': 0.0, 'gather': 0.0, 'rows': 0, 'uniq': 0}
_POOL = {}


def _pread_rows(tab, rows):
    """Read rows (sorted unique) of the weight and scale tables with os.pread from a thread pool."""
    pw, ow, _, cw = tab.ent['w']; ps, os_, _, cs = tab.ent['s']
    if 'pool' not in _POOL:
        _POOL['pool'] = ThreadPoolExecutor(int(os.environ.get('DSV4_KP_ENGRAM_THREADS', '16')))
        _POOL['fd'] = {}
    fds = _POOL['fd']
    for p in (pw, ps):
        if p not in fds:
            fds[p] = os.open(p, os.O_RDONLY)
    n = len(rows)
    w = np.empty((n, cw), np.uint8); s = np.empty((n, cs), np.uint8)
    fw, fs = fds[pw], fds[ps]

    def job(a, b):
        for i in range(a, b):
            r = int(rows[i])
            w[i] = np.frombuffer(os.pread(fw, cw, ow + r * cw), np.uint8)
            s[i] = np.frombuffer(os.pread(fs, cs, os_ + r * cs), np.uint8)
    step = max(8, n // 64 + 1)
    list(_POOL['pool'].map(lambda ab: job(*ab), [(a, min(n, a + step)) for a in range(0, n, step)]))
    return w, s


class _Table:
    def __init__(self, ent):
        pw, ow, r, c = ent['w']; ps, os_, r2, c2 = ent['s']
        assert r == r2
        self.w = np.memmap(pw, dtype=np.uint8, mode='r', offset=ow, shape=(r, c))
        self.s = np.memmap(ps, dtype=np.uint8, mode='r', offset=os_, shape=(r2, c2))
        self.ent = ent

    def check(self, rows, w_got, s_got):
        pw, ow, r, c = self.ent['w']; ps, os_, _, c2 = self.ent['s']
        with open(pw, 'rb') as f:
            for i, row in enumerate(rows[:64]):
                f.seek(ow + int(row) * c); assert f.read(c) == w_got[i].tobytes(), 'weight row mismatch'
        with open(ps, 'rb') as f:
            for i, row in enumerate(rows[:64]):
                f.seek(os_ + int(row) * c2); assert f.read(c2) == s_got[i].tobytes(), 'scale row mismatch'


def stage(emb, indices):
    """-> (compact ids [T, TOTAL] int64 on device, w [n,dim] fp8 dev, s [n,dim/bs] u8 dev)."""
    tab = emb._kp_pc
    t0 = time.perf_counter()
    ids = indices.to('cpu', non_blocking=False).to(torch.int64)
    _T['sync'] += time.perf_counter() - t0
    T = ids.shape[0]
    hs, ln = emb.head_start, emb.part_n_hash_cols
    he = min(hs + ln, emb.n_hash_cols)
    comp = torch.full((T, ids.shape[1]), -1, dtype=torch.int64)
    loc = ids[:, hs:he]
    owned = (loc >= emb.vocab_start_idx) & (loc < emb.vocab_end_idx)
    sel = loc[owned].numpy()
    n = sel.shape[0]
    sub = torch.full_like(loc, -1)
    sub[owned] = torch.arange(n, dtype=torch.int64) + emb.vocab_start_idx
    comp[:, hs:he] = sub
    if n:
        t1 = time.perf_counter()
        uniq, inv = np.unique(sel, return_inverse=True)
        if os.environ.get('DSV4_KP_ENGRAM_PREAD', '1') == '1' and len(uniq) <= int(os.environ.get('DSV4_KP_ENGRAM_PREAD_MAX', '16384')):
            wu, su = _pread_rows(tab, uniq)          # parallel positional reads (GIL released) -> concurrent page faults
        else:
            wu = tab.w[uniq]; su = tab.s[uniq]
        w = wu[inv]; s = su[inv]
        _T['gather'] += time.perf_counter() - t1; _T['rows'] += n; _T['uniq'] += len(uniq)
    else:
        w = np.zeros((1, tab.w.shape[1]), np.uint8); s = np.zeros((1, tab.s.shape[1]), np.uint8)
    if _ST['selfcheck'] > 0 and n:
        _ST['selfcheck'] -= 1
        tab.check(sel, w, s)
        _log('selfcheck OK layer %d: %d rows byte-equal to file' % (tab.ent['layer'], min(n, 64)))
    dev = indices.device
    wt = torch.from_numpy(w).to(dev).view(torch.float8_e4m3fn)
    st = torch.from_numpy(s).to(dev)
    _ST['lookups'] += 1; _ST['rows'] += n
    _T['n'] += 1
    if _T['n'] % 200 == 0:
        _log('timing over %d lookups: sync %.1f ms, gather %.1f ms, rows %.0f (uniq %.0f) per lookup' % (
            _T['n'], _T['sync'] / _T['n'] * 1e3, _T['gather'] / _T['n'] * 1e3, _T['rows'] / _T['n'], _T['uniq'] / _T['n']))
    return comp.to(dev), wt, st


def install():
    if _ST['installed'] or os.environ.get('DSV4_KP_ENGRAM_PC') != '1':
        return False
    from vllm.model_executor.model_loader import weight_utils as wu
    from vllm.models.deepseek_v41.common import engram as ce
    if os.environ.get('DSV4_KP_VLLM034') == '1':
        from vllm.models.deepseek_v41.common import engram as ne
    else:
        from vllm.models.deepseek_v41.nvidia import engram as ne

    orig_skip = wu.should_skip_weight

    def should_skip_weight(name, *a, **k):
        if _TABLE_RE.search(name):
            return True
        return orig_skip(name, *a, **k)
    wu.should_skip_weight = should_skip_weight

    def _tables():
        if _ST['tables'] is None:
            d = os.environ.get('DSV4_KP_ENGRAM_DIR')
            if not d:
                from vllm.config import get_current_vllm_config
                d = get_current_vllm_config().model_config.model
            _ST['tables'] = _index_tables(d)
            _log('indexed %d Engram tables in %s' % (len(_ST['tables']), d))
        return _ST['tables']

    def _allocate_weights(self):
        ent = _tables()[self.num_embeddings]
        self._kp_pc = _Table(ent)
        _log('layer %d rank-slice rows [%d,%d) -> page-cache (no pin, no load)' % (ent['layer'], self.vocab_start_idx, self.vocab_end_idx))
        return (torch.zeros(1, self.dim, dtype=torch.float8_e4m3fn, device='cpu'),
                torch.zeros(1, self.dim // self.block_size, dtype=torch.uint8, device='cpu'))
    ne.ParallelEngramEmbedding._allocate_weights = _allocate_weights

    def _storage(self):
        return self._kp_pc_cur

    ne.ParallelEngramEmbedding._storage = _storage
    base_lookup = ce.ParallelEngramEmbedding.lookup

    def lookup(self, indices, out, background=False):
        if getattr(self, '_kp_pc', None) is None:
            return base_lookup(self, indices, out, background)
        comp, w, s = stage(self, indices)
        self._kp_pc_cur = (w, s)
        try:
            return base_lookup(self, comp, out, background)
        finally:
            self._kp_pc_cur = None
    ne.ParallelEngramEmbedding.lookup = lookup

    _ST['installed'] = True
    _log('installed (selfcheck %d)' % _ST['selfcheck'])
    return True
