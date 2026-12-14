"""CPU search for the accumulation order of torch.mm(x_bf16, W_bf16.T, out_dtype=float32) from the j16ku2 probe dump.
Model family (Tensile-style): the K loop is cut into chunks of DEPTH; chunk c goes to split accumulator c % SPLIT; each
accumulator adds its terms in ascending k (FMA or mul+add); the SPLIT partial sums are then combined in a fixed order."""
import itertools, sys
import numpy as np

d = np.load(sys.argv[1] if len(sys.argv) > 1 else
            '/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-recovery-20261027/fast-correct-dspark-20261104/retrieval-j16ku2/kp-mm-probe.npz')


def accumulate(terms_x, terms_w, depth, split, fma):
    """terms_*: [cases, K] float32. Returns [split, cases] float32 partial sums."""
    cases, K = terms_x.shape
    acc = np.zeros((split, cases), dtype=np.float32)
    for k in range(K):
        s = (k // depth) % split
        if fma:
            acc[s] = (terms_x[:, k].astype(np.float64) * terms_w[:, k].astype(np.float64) + acc[s].astype(np.float64)).astype(np.float32)
        else:
            acc[s] = acc[s] + (terms_x[:, k] * terms_w[:, k]).astype(np.float32)
    return acc


def combine(acc, order):
    total = acc[order[0]].copy()
    for s in order[1:]:
        total = (total + acc[s]).astype(np.float32)
    return total


big = np.float32(2 ** 27)
probe = d['probe_x']
X = np.ones((4096, 4096), dtype=np.float32); X[np.arange(4096), np.arange(4096)] = big
W1 = np.ones((4096, 4096), dtype=np.float32)
best = []
for depth in (8, 16, 24, 32, 48, 64, 96):
    for split in (1, 2, 3, 4, 6):
        acc = accumulate(X, W1, depth, split, False)
        for order in itertools.permutations(range(split)):
            match = int((combine(acc, order) == probe).sum())
            best.append((match, depth, split, order))
best.sort(reverse=True)
print('probe matches (of 4096): top', best[:6])
match, depth, split, order = best[0]
for n in (64, 160, 512):
    x, w, ref = d['x_%d' % n], d['w_%d' % n], d['ref_%d' % n]
    for fma in (True, False):
        out = np.zeros_like(ref)
        for m in range(x.shape[0]):
            acc = accumulate(np.repeat(x[m:m + 1], w.shape[0], axis=0), w, depth, split, fma)
            out[m] = combine(acc, order)
        print('random N=%d depth=%d split=%d order=%s fma=%s: bitwise equal %d of %d' % (
            n, depth, split, order, fma, int((out.view(np.int32) == ref.view(np.int32)).sum()), ref.size))
