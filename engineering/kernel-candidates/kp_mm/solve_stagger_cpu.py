"""CPU-only test of circular K-loop staggering in depth-16, split-3 BLAS.

Workgroup-dependent cyclic K-loop starts can explain column-tile differences
without changing either the chunk size or final partial-add association.
The structural probe alone is ambiguous: also validate against random data.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

K = 4096
ORDERS = list(itertools.permutations(range(3)))


def structural(offset, order):
    # Simulate one big term amongst ones analytically, including FP32 rounding.
    step = (np.arange(K) - offset) % K
    lane = (step // 16) % 3
    before = (step // 48) * 16 + step % 16
    counts = np.bincount((np.arange(K) // 16) % 3, minlength=3)
    acc = np.repeat(counts[:, None], K, axis=1).astype(np.float32)
    acc[lane, np.arange(K)] = np.float32(2 ** 27) + before.astype(np.float32)
    return (acc[order[0]] + acc[order[1]]) + acc[order[2]]


def random_prediction(x, w, offset, order):
    assert x.shape[1] == w.shape[1] == K
    acc = np.zeros((3, x.shape[0], w.shape[0]), dtype=np.float32)
    for step in range(K):
        k = (step + offset) % K
        acc[(step // 16) % 3] += x[:, k, None] * w[None, :, k]
    return (acc[order[0]] + acc[order[1]]) + acc[order[2]]


def analyze(path):
    report = dict(input=str(path), hypothesis='depth16/split3 circular K-start, offset multiple16', profiles={})
    candidates = [(offset, order, structural(offset, order))
                  for offset in range(0, K, 16) for order in ORDERS]
    with np.load(path, allow_pickle=False) as data:
        names = [name for name in data.files if name.startswith('probe_n') or name.startswith('probe_m')]
        if 'probe_x' in data:
            names.append('probe_x')
        for name in names:
            profiles = np.atleast_2d(data[name])
            cols_name = name.replace('probe_', 'cols_')
            columns = data[cols_name] if cols_name in data else [0] * len(profiles)
            rows = []
            for col, profile in zip(columns, profiles):
                matches = [(int(np.count_nonzero(predicted.view(np.uint32) == profile.view(np.uint32))), offset, order)
                           for offset, order, predicted in candidates]
                best = max(score for score, _, _ in matches)
                winners = [dict(offset=offset, order=order) for score, offset, order in matches if score == best]
                rows.append(dict(column=int(col), matches=best, total=K, candidates=winners))
            report['profiles'][name] = rows
        if 'probe_x' in data:
            # Old dump: known first tile. Validate the derived ascending model.
            checks = {}
            for n in (64, 160, 512):
                x, w, ref = (data[f'{key}_{n}'] for key in ('x', 'w', 'ref'))
                predicted = random_prediction(x, w[:128], 0, (0, 1, 2))
                checks[str(n)] = bool(np.array_equal(predicted.view(np.uint32), ref[:, :128].view(np.uint32)))
            report['known_first_tile_random_exact'] = checks
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = analyze(args.input)
    text = json.dumps(report, indent=2)
    if args.output:
        with args.output.open('x') as stream:
            stream.write(text + '\n')
    print(text)
