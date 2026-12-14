"""Test tile-dependent cyclic partial sums, including BLAS's K-tail handling.

All CPU; does not change the BLAS reference or accept approximate equality.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

K = 4096
ORDERS = list(itertools.permutations(range(3)))


def indices(tile, mode):
    shift = (tile % 8) * 8
    sequences = []
    for lane in range(3):
        chunks = list(range(lane, 256, 3))
        if mode == 'fixed_tail' and lane == 0:
            tail = chunks.pop()
        else:
            tail = None
        shift_lane = shift % len(chunks)
        chunks = chunks[shift_lane:] + chunks[:shift_lane]
        if tail is not None:
            chunks.append(tail)
        sequences.append(np.array([chunk * 16 + i for chunk in chunks for i in range(16)]))
    return sequences


def structural(tile, mode, order):
    acc = np.zeros((3, K), dtype=np.float32)
    for lane, sequence in enumerate(indices(tile, mode)):
        acc[lane] = len(sequence)
        acc[lane, sequence] = np.float32(2 ** 27) + np.arange(len(sequence), dtype=np.float32)
    return (acc[order[0]] + acc[order[1]]) + acc[order[2]]


def random_partials(x, w, tile, mode):
    acc = np.zeros((3, x.shape[0], w.shape[0]), dtype=np.float32)
    for lane, sequence in enumerate(indices(tile, mode)):
        for k in sequence:
            acc[lane] += x[:, k, None] * w[None, :, k]
    return acc


def analyze(path):
    report = dict(input=str(path), structures={}, random={})
    with np.load(path, allow_pickle=False) as data:
        for mode in ('rotate_each_partial', 'fixed_tail'):
            structure = []
            for n in (160, 512, 1024, 2048):
                for col, profile in zip(data[f'cols_n{n}'], data[f'probe_n{n}']):
                    predicted = structural(int(col) // 128, mode, (0, 1, 2))
                    structure.append(dict(n=n, col=int(col), equal=int(np.count_nonzero(predicted.view(np.uint32) == profile.view(np.uint32))), total=K))
            report['structures'][mode] = structure
            if not all(row['equal'] == K for row in structure):
                continue
            random_results = []
            for n in (64, 160, 512, 1024, 2048):
                w = data[f'w_n{n}']
                for m in (1, 4, 8, 12, 16):
                    x, ref = data[f'x_m{m}_n{n}'], data[f'ref_m{m}_n{n}']
                    assert x.shape == (m, K) and w.shape == (n, K) and ref.shape == (m, n)
                    counts = np.zeros(6, dtype=np.int64)
                    for start in range(0, n, 128):
                        acc = random_partials(x, w[start:start + 128], start // 128, mode)
                        for i, order in enumerate(ORDERS):
                            predicted = (acc[order[0]] + acc[order[1]]) + acc[order[2]]
                            counts[i] += np.count_nonzero(predicted.view(np.uint32) == ref[:, start:start + 128].view(np.uint32))
                    random_results.append(dict(m=m, n=n, total=int(ref.size), orders=[dict(order=order, equal=int(count)) for order, count in zip(ORDERS, counts)]))
            report['random'][mode] = random_results
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = analyze(args.input)
    if args.output:
        with args.output.open('x') as stream:
            json.dump(result, stream, indent=2)
    print(json.dumps(result))
