"""CPU-only validation of every final-add permutation, not a structural tie winner.

The one-large-term probe cannot distinguish the six three-partial permutations.
Validate each on random BF16 products and report column bands separately.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np


def analyze(path, rows=4):
    results = {}
    with np.load(path, allow_pickle=False) as data:
        for n in (64, 160, 512):
            if f'x_{n}' in data:
                x, w, ref = (data[f'{name}_{n}'] for name in ('x', 'w', 'ref'))
            else:
                x, w, ref = data[f'x_m{rows}_n{n}'], data[f'w_n{n}'], data[f'ref_m{rows}_n{n}']
            assert x.dtype == w.dtype == ref.dtype == np.float32
            assert x.ndim == w.ndim == ref.ndim == 2
            assert x.shape[1] == w.shape[1] == 4096
            assert ref.shape == (x.shape[0], w.shape[0])
            assert np.isfinite(x).all() and np.isfinite(w).all() and np.isfinite(ref).all()
            # BF16 products are exactly representable in FP32 for this finite,
            # normal-range data. Verify instead of assuming FMA equivalence.
            for row in x:
                exact = row.astype(np.float64)[None, :] * w.astype(np.float64)
                assert np.array_equal(exact, exact.astype(np.float32).astype(np.float64))
            acc = np.zeros((3, *ref.shape), dtype=np.float32)
            for k in range(x.shape[1]):
                slot = (k // 16) % 3
                acc[slot] += x[:, k, None] * w[None, :, k]
            orders = []
            for order in itertools.permutations(range(3)):
                out = (acc[order[0]] + acc[order[1]]) + acc[order[2]]
                equal = out.view(np.uint32) == ref.view(np.uint32)
                bands = []
                for first in range(0, n, 128):
                    part = equal[:, first:first + 128]
                    bands.append(dict(first_column=first, equal=int(part.sum()), total=int(part.size)))
                orders.append(dict(order=order, equal=int(equal.sum()), total=int(equal.size), bands=bands))
            results[str(n)] = orders
    return dict(input=str(path), hypothesis=dict(depth=16, split=3), results=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--rows', type=int, default=4, choices=(1, 4, 8, 12, 16))
    args = parser.parse_args()
    report = analyze(args.input, args.rows)
    text = json.dumps(report, indent=2)
    if args.output:
        with args.output.open('x') as stream:
            stream.write(text + '\n')
    print(text)
