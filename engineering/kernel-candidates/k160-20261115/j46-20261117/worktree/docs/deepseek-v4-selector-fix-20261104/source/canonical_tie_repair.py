"""Minimal deterministic tie-break for the prefill selector's selected SET.

Contract (matches the native stride-1 local-index representation):

  * non-tied selection is preserved exactly;
  * the top-k cardinality is preserved;
  * selected IDs stay valid, unique and inside the row range;
  * candidates whose FP32 score equals the boundary score are resolved to the
    LOWEST column index, independent of the native thread/atomic order.

This is the same canonical-tie idea as the existing
``boundary43_stable_topk_local.stabilize_indexer_topk_`` experiment, reduced to
the smallest testable operation.  It does not touch scoring, masking, attention
or the canonical consumption correction.
"""

from __future__ import annotations

import selector_reference as sr


def repair_row(scores: list[float], start: int, end: int, k: int,
               native: list[int]) -> list[int]:
    """Return a canonical selected row of length ``k`` (local index space).

    ``native`` is the captured kernel output; its ORDER is not trusted and its
    membership is repaired only where exact ties straddle the cutoff.
    """
    if len(native) != k:
        raise ValueError("native selection width must equal k")
    c = sr.cutoff(scores, start, end, k)
    if c.n_equal == 0 or not c.ambiguous:
        return list(native)
    # Which selected entries are at the boundary score?
    kbits = sr.f32_bits(c.kth_value)
    selected_valid = [v for v in native if v >= 0]
    tied_selected = [v for v in selected_valid if sr.f32_bits(scores[start + v]) == kbits]
    if len(tied_selected) != c.n_slots:
        raise ValueError("native tie count does not match the cutoff contract")
    # Canonical replacement: the lowest n_slots tied columns, ascending.
    canonical = sr.tied_indices(scores, start, end, c.kth_value)[: c.n_slots]
    canonical_set = set(canonical)
    tied_set = set(tied_selected)
    repaired = []
    replaced = False
    for v in native:
        if v >= 0 and v in tied_set and not replaced:
            repaired.extend(sorted(canonical_set))
            replaced = True
        elif v >= 0 and v in tied_set:
            continue
        else:
            repaired.append(v)
    if not replaced:
        raise ValueError("boundary ties were not located in the native row")
    # Canonicalise order too: ascending local index, -1 padding last.
    valid = sorted(x for x in repaired if x >= 0)
    return valid + [-1] * (k - len(valid))
