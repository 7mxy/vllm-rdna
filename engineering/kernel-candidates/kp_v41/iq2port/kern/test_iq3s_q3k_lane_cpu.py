"""CPU check of the kp_iq deq8 lane mapping for IQ3_S (21) and Q3_K (11): a line-by-line Python transliteration of the
device branches, per lane (il = tid/8, ib = tid%8 -> values 32*ib + 8*il .. +8), vs gguf-py dequantization, on real blocks
from the unsloth UD-IQ3_XXS shard. usage: test_iq3s_q3k_lane_cpu.py SHARD.gguf"""
import sys
import numpy as np
sys.path.insert(0, '/opt/deepseek-v41/kernels/kp_v41/iq2port/venv/lib/python3.12/site-packages')
from gguf import GGUFReader, quants
from gguf.constants import GGMLQuantizationType as Q

IQ3S_GRID = np.asarray(quants.IQ3_S.grid_map if hasattr(quants.IQ3_S, 'grid_map') else None)
KMASK = [1, 2, 4, 8, 16, 32, 64, 128]


def f16(b, o):
    return float(np.frombuffer(bytes(b[o:o + 2]), dtype=np.float16)[0])


def grid_iq3s():
    quants.IQ3_S.init_grid()
    g = quants.IQ3_S.grid                     # [512, 4] values
    return np.asarray(g).reshape(512, 4)


def deq8_iq3s(b, tid, G):
    il, ib = tid // 8, tid % 8
    D = np.float32(f16(b, 0))
    qs = b[2:66]; qh = b[66:74]; signs_ = b[74:106]; scales = b[106:110]
    q = qs[8 * ib:]
    g1 = G[int(q[2 * il + 0]) | ((int(qh[ib]) << (8 - 2 * il)) & 256)]
    g2 = G[int(q[2 * il + 1]) | ((int(qh[ib]) << (7 - 2 * il)) & 256)]
    d = np.float32(D * np.float32(1 + 2 * ((scales[ib // 2] >> 4 * (ib % 2)) & 0xf)))
    s = signs_[4 * ib + il]
    v = [0.0] * 8
    for j in range(4):
        v[j] = np.float32(np.float32(d * np.float32(g1[j])) * (-1.0 if s & KMASK[j] else 1.0))
        v[j + 4] = np.float32(np.float32(d * np.float32(g2[j])) * (-1.0 if s & KMASK[j + 4] else 1.0))
    return v


def deq8_q3k(b, tid):
    il, ib = tid // 8, tid % 8
    hm = b[0:32]; qs = b[32:96]; sc = b[96:108]; D = np.float32(f16(b, 108))
    n, j, is0 = ib // 4, ib % 4, il // 2
    is_ = 8 * n + 2 * j + is0
    if is_ < 4:
        us = (sc[is_] & 0xF) | (((sc[is_ + 8] >> 0) & 3) << 4)
    elif is_ < 8:
        us = (sc[is_] & 0xF) | (((sc[is_ + 4] >> 2) & 3) << 4)
    elif is_ < 12:
        us = (sc[is_ - 8] >> 4) | (((sc[is_] >> 4) & 3) << 4)
    else:
        us = (sc[is_ - 8] >> 4) | (((sc[is_ - 4] >> 6) & 3) << 4)
    us = np.int8(np.uint8(us))
    dl = np.float32(D * np.float32(int(us) - 32))
    m, shift = 1 << (4 * n + j), 2 * j
    q = qs[32 * n:]
    v = []
    for jj in range(8):
        l = 8 * il + jj
        val = int(np.int8((q[l] >> shift) & 3)) - (0 if hm[l] & m else 4)
        v.append(np.float32(dl * np.float32(val)))
    return v


KV_FP4 = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]


def e8m0(x):
    bits = 0x00400000 if x == 0 else (int(x) << 23)
    return np.array([bits], np.uint32).view(np.float32)[0]


def deq8_mxfp4(b, tid):
    il, ib = tid // 8, tid % 8
    blk = b[17 * ib:17 * (ib + 1)]
    d = e8m0(blk[0])
    qs = blk[1:17]
    v = []
    for jj in range(8):
        q = qs[8 * (il % 2) + jj]
        nib = (q & 0xf) if il < 2 else (q >> 4)
        v.append(np.float32(np.float32(d * np.float32(KV_FP4[nib])) * np.float32(0.5)))
    return v


def main(path):
    r = GGUFReader(path, 'r')
    G = grid_iq3s()
    BB = {Q.IQ3_S: 110, Q.Q3_K: 110, Q.MXFP4: 136}
    want = [Q[x] for x in sys.argv[2].split(',')] if len(sys.argv) > 2 else list(BB)
    done = {k: 0 for k in want}
    for t in r.tensors:
        if t.tensor_type not in done or done[t.tensor_type] >= 3:
            continue
        bb = BB[t.tensor_type]
        raw = np.asarray(t.data).reshape(-1)[: bb * 4096]          # first 4096 superblocks
        ref = quants.dequantize(raw, t.tensor_type).reshape(-1).astype(np.float32)
        nb = len(raw) // bb
        for k in range(nb):
            b = raw[bb * k:bb * (k + 1)]
            for tid in range(32):
                il, ib = tid // 8, tid % 8
                v = deq8_iq3s(b, tid, G) if t.tensor_type == Q.IQ3_S else (deq8_q3k(b, tid) if t.tensor_type == Q.Q3_K else deq8_mxfp4(b, tid))
                o = 256 * k + 32 * ib + 8 * il
                if not np.array_equal(np.asarray(v, np.float32).view(np.uint32), ref[o:o + 8].view(np.uint32)):
                    raise SystemExit('MISMATCH %s %s block %d lane %d: %s vs %s' % (t.name, t.tensor_type.name, k, tid, v, ref[o:o + 8]))
        done[t.tensor_type] += 1
        print('OK', t.name, t.tensor_type.name, nb, 'superblocks bitwise')
    assert all(v >= 1 for v in done.values()), done
    print('PASS')


if __name__ == '__main__':
    main(sys.argv[1])
