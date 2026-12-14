"""CPU solver for the BF16-out lm_head kernel (Tensile MT32x128x16 GSU1 SU32 SUS256: ONE fp32 accumulator per output).
Cancellation probe (+2^24 at p, -2^24 at q, 1 at r): with a single sequential accumulator the output is 0 iff q is the
last of the three in K-sequence order. For each column find all circular start offsets o (multiple of 16) consistent
with all probe sets; then group by 32/64/128-column tiles."""
import json, sys
import numpy as np
A = sys.argv[1]
d = np.load(A + '/kp-lmhead-order.npz', mmap_mode='r')
K, N = 4096, 32320
offs = np.arange(0, K, 16)
ok = np.ones((N, len(offs)), bool)
for s in range(6):
    p, q, r = d['probe%d_pqr' % s]
    out = d['probe%d_m4' % s]
    assert set(np.unique(out)) <= {0.0, 1.0}
    for i, o in enumerate(offs):
        pp, qq, rr = (p - o) % K, (q - o) % K, (r - o) % K
        pred0 = (qq > pp) & (qq > rr)
        ok[:, i] &= (pred0 == (out == 0))
cnt = ok.sum(1)
print('columns with 0 consistent offsets:', int((cnt == 0).sum()), ' unique:', int((cnt == 1).sum()), ' max:', int(cnt.max()))
best = np.where(cnt == 1, ok.argmax(1), -1)
for T in (32, 64, 128):
    tiles = best[: (N // T) * T].reshape(-1, T)
    uni = [np.unique(t[t >= 0]) for t in tiles]
    print('tile', T, 'tiles with one offset:', sum(len(u) == 1 for u in uni), '/', len(uni))
t32 = [np.unique(t[t >= 0]) for t in best[:(N // 32) * 32].reshape(-1, 32)]
seq = [int(offs[u[0]]) if len(u) == 1 else None for u in t32]
print('first 40 tile32 offsets:', seq[:40])
json.dump(dict(tile32_offsets=seq), open(A + '/bf16-order-solve.json', 'w'))
for T in (32, 64, 128, 256):
    tk = ok[:(N // T) * T].reshape(-1, T, len(offs)).all(1)
    c = tk.sum(1)
    print('T', T, 'tiles none:', int((c == 0).sum()), 'unique:', int((c == 1).sum()), 'of', len(c))
    if (c == 0).sum() == 0:
        o = [int(offs[np.flatnonzero(row)[0]]) if row.sum() == 1 else [int(offs[i]) for i in np.flatnonzero(row)][:4] for row in tk]
        print('  offsets first 48:', o[:48])
        json.dump(dict(T=T, offsets=o), open(A + '/bf16-order-solve-T%d.json' % T, 'w'))
