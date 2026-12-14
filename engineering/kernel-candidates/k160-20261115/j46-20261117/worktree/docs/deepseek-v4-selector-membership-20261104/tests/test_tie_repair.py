"""CPU tests for the deterministic tie-break repair.

Run:  python3 test_tie_repair.py
"""

from __future__ import annotations

import itertools
import random
import struct

import canonical_tie_repair as ctr
import selector_reference as sr


def _f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def test_repair_canonicalises_cutoff_tie():
    scores = [_f32(1000.0 - i) for i in range(510)]
    scores += [_f32(-3.25)] * 4
    scores += [_f32(-9.0 - i) for i in range(400)]
    k = 512
    tied = sr.tied_indices(scores, 0, len(scores), sr.cutoff(scores, 0, len(scores), k).kth_value)
    canonical = None
    for perm in itertools.permutations(tied):
        native = list(perm[:2]) + [i for i in range(510)] + [-1] * (k - 512)
        # pad to width k
        native = [v for v in perm[:2]] + list(range(510))
        native += [-1] * (k - len(native))
        out = ctr.repair_row(scores, 0, len(scores), k, native)
        memb = frozenset(v for v in out if v >= 0)
        if canonical is None:
            canonical = memb
        assert memb == canonical, (perm, memb, canonical)
    assert canonical == frozenset(sr.deterministic_set(scores, 0, len(scores), k))


def test_repair_is_noop_without_tie():
    random.seed(11)
    scores = [_f32(random.uniform(-4, 4)) for _ in range(3000)]
    k = 512
    native = list(range(k)) + [-1] * (k - k)  # arbitrary valid row
    native = [i for i in range(k)]
    out = ctr.repair_row(scores, 0, 3000, k, native)
    assert frozenset(v for v in out if v >= 0) == frozenset(range(k))


def test_repair_preserves_nontied_ranking():
    scores = [_f32(5.0 - i * 0.01) for i in range(600)]
    scores[7] = _f32(1.0)
    scores[8] = _f32(1.0)   # duplicate but both well inside the top-k
    k = 512
    native = list(range(k))
    out = ctr.repair_row(scores, 0, 600, k, native)
    assert frozenset(v for v in out if v >= 0) == frozenset(range(k))


def test_repair_rejects_bad_width():
    try:
        ctr.repair_row([1.0, 2.0], 0, 2, 4, [0, 1])
    except ValueError:
        return
    raise AssertionError("expected ValueError")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print("%d tests passed" % len(tests))
