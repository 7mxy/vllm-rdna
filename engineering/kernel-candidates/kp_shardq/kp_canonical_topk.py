"""Canonical, batch-invariant, exact per-row top-k for the DSV4 indexer prefill.

The native top_k_per_row_prefill is batch-shape-dependent (selects different tokens when the row count
changes), which is what breaks ShardQ exactness. This computes the TRUE top-k per row, deterministically,
as a pure per-row function -> identical whether a row is processed alone or in any batch.

Contract (matches the native output the downstream attention consumes):
  - LOCAL indices: selected column minus the row's start (ks). -1 for unused slots.
  - Exactly min(valid_count, topk) real entries per row; rest = -1.
  - Selection = the topk largest logits in [ks, ke); ties at the cutoff broken by LOWEST GLOBAL column.
  - Output order within a row: ascending local index (deterministic; attention is set-based so order is free,
    but a fixed order makes it byte-reproducible).

Batch-invariant by construction: every row's result depends only on that row's logits + ks/ke.
Reference (torch, not fast) to PROVE exactness; an optimized kernel is the production follow-up.
"""
import torch


def canonical_topk_local(logits, ks, ke, topk, pad=-1):
    """logits [R, C] fp32 (masked positions may be -inf); ks,ke [R] int. Returns indices [R, topk] int64
    of LOCAL (col-ks) selected columns, ascending, pad-filled. Pure per-row."""
    R, C = logits.shape
    dev = logits.device
    cols = torch.arange(C, device=dev)
    valid = (cols.unsqueeze(0) >= ks.unsqueeze(1)) & (cols.unsqueeze(0) < ke.unsqueeze(1))
    neg = torch.finfo(torch.float32).min
    v = torch.where(valid & torch.isfinite(logits), logits.float(), torch.full_like(logits, neg, dtype=torch.float32))
    valid_cnt = valid.sum(dim=1)  # [R]
    k = int(min(topk, C))
    # cutoff = the k-th largest value per row (topk is >= needed; kthvalue on the top block)
    topv, _ = v.topk(k, dim=1)                      # [R, k] descending-ish (values only; ties unordered)
    kth = valid_cnt.clamp(max=k) - 1                # index of the last REAL selected per row (0-based)
    kth = kth.clamp(min=0)
    cutoff = topv.gather(1, kth.view(-1, 1)).squeeze(1)  # [R] the cutoff value (k-th largest among valid)
    # select: strictly-greater are unambiguous; ties (== cutoff) filled by lowest global col until topk.
    strictly = v > cutoff.view(-1, 1)               # [R, C]
    ties = (v == cutoff.view(-1, 1)) & valid
    n_strict = strictly.sum(dim=1)                  # [R]
    want = valid_cnt.clamp(max=topk)                # real entries wanted per row
    n_ties_needed = (want - n_strict).clamp(min=0)  # how many tie cols to add
    # rank ties by ascending column; keep the first n_ties_needed
    tie_rank = ties.cumsum(dim=1) - 1               # 0-based order among ties (ascending col)
    tie_keep = ties & (tie_rank < n_ties_needed.view(-1, 1))
    selected = strictly | tie_keep                  # [R, C] exactly `want` True per row
    # emit local indices ascending, pad to topk
    out = torch.full((R, topk), pad, dtype=torch.int64, device=dev)
    sel_rank = selected.cumsum(dim=1) - 1           # position within the row's selection
    rows, colsel = torch.where(selected)
    pos = sel_rank[rows, colsel]
    within = pos < topk
    out[rows[within], pos[within]] = (colsel[within] - ks[rows[within]]).to(torch.int64)
    return out


# ---------------------------------------------------------------------------
def _test():
    torch.manual_seed(3)
    topk = 16
    for R in (1, 5, 40, 200):
        C = 300
        ks = torch.randint(0, 50, (R,))
        ke = ks + torch.randint(1, C - 50, (R,))
        logits = torch.randn(R, C)
        # add deliberate ties (quantize) so tie-breaking is exercised heavily
        logits = (logits * 4).round() / 4
        full = canonical_topk_local(logits, ks, ke, topk)
        # batch-invariance: compute each row ALONE and in random sub-batches; must match the full-batch rows.
        perm = torch.randperm(R)
        for sub in (perm[: R // 2], perm[R // 2:], perm[:1], perm):
            if len(sub) == 0:
                continue
            got = canonical_topk_local(logits[sub], ks[sub], ke[sub], topk)
            assert torch.equal(got, full[sub]), (R, len(sub))
        # correctness: selected set == true top-k by (value desc, col asc)
        for r in range(R):
            lo, hi = ks[r].item(), ke[r].item()
            vals = logits[r, lo:hi]
            order = sorted(range(hi - lo), key=lambda j: (-vals[j].item(), j))
            want = min(topk, hi - lo)
            ref_local = sorted(order[:want])
            got_local = sorted(int(x) for x in full[r].tolist() if x >= 0)
            assert got_local == ref_local, (r, got_local[:5], ref_local[:5])
    print("kp_canonical_topk: ALL TESTS PASS (batch-invariant + exact top-k with canonical ties)")


if __name__ == '__main__':
    _test()
