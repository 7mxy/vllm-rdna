"""CPU tests for the prefill selector set contract.

Run:  python3 test_selector_contract.py
"""

from __future__ import annotations

import itertools
import random
import struct

import selector_reference as sr


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def test_no_tie_is_order_invariant():
    random.seed(7)
    scores = [_f32(random.uniform(-8, 8)) for _ in range(4000)]
    k, start, end = 512, 0, 4000
    c = sr.cutoff(scores, start, end, k)
    assert not c.ambiguous
    ref = sr.deterministic_set(scores, start, end, k)
    tied = sr.tied_indices(scores, start, end, c.kth_value)
    for _ in range(50):
        random.shuffle(tied)
        assert sr.kernel_set(scores, start, end, k, tied) == ref


def test_cutoff_tie_makes_set_nondeterministic():
    # 510 distinct scores above the boundary, then four candidates tied exactly
    # at the boundary with only two slots left.
    scores = [_f32(1000.0 - i) for i in range(510)]
    scores += [_f32(-3.25)] * 4
    scores += [_f32(-9.0 - i) for i in range(400)]
    k, start, end = 512, 0, len(scores)
    c = sr.cutoff(scores, start, end, k)
    assert c.n_above == 510 and c.n_equal == 4 and c.n_slots == 2 and c.ambiguous
    tied = sr.tied_indices(scores, start, end, c.kth_value)
    assert len(tied) == 4
    outcomes = set()
    for perm in itertools.permutations(tied):
        outcomes.add(frozenset(sr.kernel_set(scores, start, end, k, list(perm))))
    # C(4,2) = 6 distinct valid subsets, all reachable by some thread order.
    assert len(outcomes) == 6, outcomes
    # The deterministic reference is exactly one of them.
    assert frozenset(sr.deterministic_set(scores, start, end, k)) in outcomes


def test_tie_smaller_than_slots_is_stable():
    scores = [_f32(1000.0 - i) for i in range(509)]
    scores += [_f32(-3.25)] * 3        # all three fit in the last slots
    scores += [_f32(-9.0 - i) for i in range(100)]
    k = 512
    c = sr.cutoff(scores, 0, len(scores), k)
    assert c.n_equal == 3 and c.n_slots >= 3 and not c.ambiguous
    ref = sr.deterministic_set(scores, 0, len(scores), k)
    tied = sr.tied_indices(scores, 0, len(scores), c.kth_value)
    for perm in itertools.permutations(tied):
        assert sr.kernel_set(scores, 0, len(scores), k, list(perm)) == ref


def test_signed_zero_and_negative_scores():
    # -0.0 and +0.0 have different bit patterns but compare equal; the kernel
    # compares raw bits, so they are distinct candidates (no false tie).
    scores = [_f32(3.0 - i * 0.001) for i in range(600)]
    scores[0] = _f32(-0.0)
    scores[1] = _f32(0.0)
    c = sr.cutoff(scores, 0, len(scores), 512)
    # +0.0 > -0.0 numerically but both are "0"; the contract uses value order.
    ref = sr.deterministic_set(scores, 0, len(scores), 512)
    tied = sr.tied_indices(scores, 0, len(scores), c.kth_value)
    assert sr.kernel_set(scores, 0, len(scores), 512, tied) == ref


def test_short_row_shortcut():
    scores = [_f32(1.0), _f32(2.0), _f32(3.0)]
    c = sr.cutoff(scores, 0, 3, 512)
    assert not c.ambiguous
    assert sr.deterministic_set(scores, 0, 3, 512) == {0, 1, 2}


def test_invalid_range_rejected():
    for args in [(-1, 5, 2), (5, 4, 2), (0, 10, 0)]:
        try:
            sr.cutoff([0.0] * 10, *args)
        except ValueError:
            continue
        raise AssertionError("expected ValueError for %r" % (args,))


def test_native_selection_invariants():
    good = [2, 1, 0, -1, -1]
    inv = sr.validate_native_selection(good, 0, 3, 5)
    assert inv["ok"], inv
    dup = [3, 3, -1, -1, -1]
    assert not sr.validate_native_selection(dup, 0, 5, 5)["unique"]
    oob = [9, -1, -1, -1, -1]
    assert not sr.validate_native_selection(oob, 0, 5, 5)["in_range"]


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print("%d tests passed" % len(tests))
