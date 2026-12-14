"""CPU tests for kp_v41_engram_async host side (real GGUF on NVMe, no GPU). python3 test_engram_async_cpu.py"""
import os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kp_v41_engram_async as A

GGUF = '/opt/deepseek-v41/archive/dsv41-engram/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf'


def tensor():
    sys.path.append('/opt/deepseek-v41/kernels/kp_v41/iq2port/venv/lib/python3.12/site-packages')
    from gguf import GGUFReader
    t = GGUFReader(GGUF, 'r').tensors[0]
    return int(t.data_offset), int(t.shape[1])


class FakeTable(A.Table):
    """Table without torch/GPU: numpy buffers, same serve()/_loop()."""
    def __init__(self, base_off, layer_base, lo, hi, hs, lh, th, max_t, cap, pool):
        self.base_off, self.layer_base, self.lo, self.hi = base_off, layer_base, lo, hi
        self.hs, self.lh, self.th, self.max_t, self.cap, self.pool = hs, lh, th, max_t, cap, pool
        self.Hn = np.zeros((max_t, lh), np.int32); self.Cn = np.zeros((cap, A.RB), np.uint8)
        self.Rn = np.full((max_t, th), -1, np.int32); self.f = np.zeros(16, np.int64)
        self.fd = os.open(GGUF, os.O_RDONLY); self.stats = dict(lookups=0, rows=0, host_ms=0.0, fail=None); self.stop = False


def reference(fd, base_off, layer_base, ids, lo, hi):
    """kp_v41_engram_nvme semantics, row by row: remap + per-row bytes."""
    owned = (ids >= lo) & (ids < hi)
    uniq = sorted(set(ids[owned].tolist()))
    pos = {v: i for i, v in enumerate(uniq)}
    remap = np.full(ids.shape, -1, np.int32)
    for idx in zip(*np.nonzero(owned)):
        remap[idx] = pos[int(ids[idx])]
    rows = [os.pread(fd, A.RB, base_off + (layer_base + v) * A.RB) for v in uniq]
    return remap, rows


def test_handshake_and_bytes():
    off, nrows = tensor()
    pool = ThreadPoolExecutor(8)
    rng = np.random.default_rng(0)
    layer_bases = [0, 384006168]
    for case in range(40):
        lb = layer_bases[case % 2]
        n_emb = 384006168 if lb == 0 else 384016682
        q = n_emb // 4; r = case % 4
        lo, hi = r * q, (r + 1) * q if r < 3 else n_emb
        th, lh = 24, 6; hs = (case % 4) * lh
        T = [1, 4, 8, 16, 512, 2048][case % 6]
        t = FakeTable(off, lb, lo, hi, hs, lh, th, 4096, 262144, pool)
        ids = rng.integers(0, n_emb, size=(T, lh)).astype(np.int64)
        ids[rng.random((T, lh)) < 0.1] = -1                          # dead ids
        if T > 4:
            ids[1:3] = ids[0]                                         # repeats -> dedup
        t.Hn[:T] = ids.astype(np.int32)
        th_ = threading.Thread(target=t._loop, daemon=True); th_.start()
        t.f[1] = T; t.f[0] = case + 1                                 # "GPU" signal
        t0 = time.time()
        while t.f[8] < case + 1:
            assert time.time() - t0 < 60 and t.stats['fail'] is None, t.stats
            time.sleep(0.0005)
        t.stop = True
        remap, rows = reference(t.fd, off, lb, ids, lo, hi)
        assert np.array_equal(t.Rn[:T, hs:hs + lh], remap), 'remap differs'
        n = len(rows)
        assert all(bytes(t.Cn[i]) == rows[i] for i in range(n)), 'row bytes differ'
        assert (t.Rn[:T, :hs] == -1).all() and (t.Rn[:T, hs + lh:] == -1).all()
    print('40 handshake cases: remap + row bytes identical to the row-by-row reference')


def test_overflow_raises():
    t = FakeTable(0, 0, 0, 10, 0, 2, 2, 4, 1, None)
    t.Hn[:2] = [[1, 2], [3, 4]]; t.f[1] = 2
    try:
        t.serve(1); raise AssertionError('expected cap overflow')
    except RuntimeError as e:
        assert 'cap' in str(e)


if __name__ == '__main__':
    A._ST['check'] = 2
    test_overflow_raises(); print('PASS test_overflow_raises')
    test_handshake_and_bytes(); print('PASS test_handshake_and_bytes')
