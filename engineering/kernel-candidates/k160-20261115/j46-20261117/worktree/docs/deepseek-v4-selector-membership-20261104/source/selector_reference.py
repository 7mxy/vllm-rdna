"""CPU reference for the DeepSeek V4 prefill Top-K selector semantics.

This module reconstructs, from first principles, the *selected set* contract of
`vllm::topKPerRowPrefill` in csrc/libtorch_stable/sampler.cu:

  * All candidates with score strictly greater than the k-th score are always
    selected (the histogram bins below the threshold bin).
  * The threshold bin -- the bin containing the k-th score -- contributes the
    remaining slots. Within the bin the kernel orders by descending score and,
    for *exactly equal* FP32 values, by the order the threads happened to claim
    the shared-memory slot (an atomicAdd), i.e. a nondeterministic order.

Therefore the selected SET is a deterministic function of the FP32 scores iff
no group of bit-identical scores straddles the top-k boundary. When such a tie
exists, which tied candidates fill the boundary slots is nondeterministic.

Nothing here mutates captured data; callers pass arrays in and read results out.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass


def f32_bits(x: float) -> int:
    """Return the IEEE-754 binary32 bit pattern of a Python float."""
    return struct.unpack("<I", struct.pack("<f", x))[0]


def load_f32(data: bytes) -> list[float]:
    if len(data) % 4:
        raise ValueError("float32 buffer is not a multiple of 4 bytes")
    return list(struct.unpack("<%df" % (len(data) // 4), data))


def load_i32(data: bytes) -> list[int]:
    if len(data) % 4:
        raise ValueError("int32 buffer is not a multiple of 4 bytes")
    return list(struct.unpack("<%di" % (len(data) // 4), data))


@dataclass(frozen=True)
class Cutoff:
    kth_value: float
    n_above: int          # candidates strictly above the k-th score
    n_equal: int          # candidates exactly equal to the k-th score
    n_slots: int          # boundary slots filled from the tied group
    ambiguous: bool       # n_equal > n_slots -> set is nondeterministic


def cutoff(scores: list[float], start: int, end: int, k: int) -> Cutoff:
    """Characterise the top-k boundary over the valid range [start, end)."""
    if not (0 <= start <= end <= len(scores)):
        raise ValueError("invalid score range")
    if k <= 0:
        raise ValueError("k must be positive")
    span = end - start
    if span <= 0:
        return Cutoff(float("nan"), 0, 0, 0, False)
    if span <= k:
        # The kernel shortcut writes every candidate and -1 padding; the set is
        # exactly the valid range, always deterministic.
        return Cutoff(min(scores[start:end]), span, 0, 0, False)
    window = scores[start:end]
    ordered = sorted(window, reverse=True)
    kth = ordered[k - 1]
    kbits = f32_bits(kth)
    n_above = 0
    n_equal = 0
    for v in window:
        b = f32_bits(v)
        if b == kbits:
            n_equal += 1
        elif v > kth:
            n_above += 1
    n_slots = k - n_above
    return Cutoff(kth, n_above, n_equal, n_slots, n_equal > n_slots)


def tied_indices(scores: list[float], start: int, end: int, kth: float) -> list[int]:
    """Absolute indices in [start, end) whose FP32 bits equal kth's bits."""
    kb = f32_bits(kth)
    return [i for i in range(start, end) if f32_bits(scores[i]) == kb]


def deterministic_set(scores: list[float], start: int, end: int, k: int) -> set[int]:
    """Reference contract: descending score, ascending index (total order)."""
    window = list(range(start, end))
    window.sort(key=lambda i: (-scores[i], i))
    return set(window[:k])


def kernel_set(scores: list[float], start: int, end: int, k: int,
               tie_order: list[int]) -> set[int]:
    """Model the native kernel's selected SET.

    `tie_order` is the order in which the tied candidates reach the shared
    slot counter (the nondeterministic atomicAdd order). It must be a
    permutation of the indices returned by `tied_indices`.
    """
    c = cutoff(scores, start, end, k)
    if c.n_equal == 0:
        return deterministic_set(scores, start, end, k)
    if not c.ambiguous:
        return deterministic_set(scores, start, end, k)
    above = {i for i in range(start, end) if scores[i] > c.kth_value}
    if len(above) != c.n_above:
        raise ValueError("tie bookkeeping mismatch")
    chosen = set(tie_order[: c.n_slots])
    return above | chosen


def validate_native_selection(selected: list[int], start: int, end: int, k: int) -> dict:
    """Invariants on a captured native top-k row (local index convention)."""
    valid = [v for v in selected if v >= 0]
    span = end - start
    out = {
        "count": len(selected),
        "n_valid": len(valid),
        "unique": len(set(valid)) == len(valid),
        "expected_valid": min(span, k),
        "in_range": all(0 <= v < span for v in valid),
        "padding_is_minus1": all(v == -1 for v in selected if v < 0),
    }
    out["valid_count_ok"] = out["n_valid"] == out["expected_valid"]
    out["ok"] = out["unique"] and out["in_range"] and out["padding_is_minus1"] and out["valid_count_ok"]
    return out
