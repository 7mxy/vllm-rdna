"""ShardQ token split (#63956) for DSV4 indexer-shard. Each prefill request is cut into 2*tp chunks; rank r
owns chunks r and 2tp-1-r (zigzag, balances causal indexer cost). Token counts per rank are equal when each
request length is divisible by 2*tp (each rank owns 2 of 2tp equal chunks = L/tp tokens), which suits the
equal-chunk kp_a2a all-to-all; a remainder is padded. Pure-python + torch index helpers, exact."""
import torch


def chunk_owner(tp):
    # chunk c in [0, 2tp) -> owning rank
    return [c if c < tp else (2 * tp - 1 - c) for c in range(2 * tp)]


def owners_for_seqlens(seq_lens, tp):
    """owners[t] = rank owning concatenated prefill token t (len == sum(seq_lens))."""
    oc = chunk_owner(tp); two_tp = 2 * tp; owners = []
    for L in seq_lens:
        for i in range(L):
            owners.append(oc[(i * two_tp) // L])
    return owners


def rank_token_index(seq_lens, tp, rank):
    """Indices (into the concatenated prefill tokens) this rank owns, in ascending order."""
    o = owners_for_seqlens(seq_lens, tp)
    return [t for t, r in enumerate(o) if r == rank]


def gather_scatter_maps(seq_lens, tp):
    """For the all-to-all: a stable per-rank token order + the inverse to restore original order."""
    o = owners_for_seqlens(seq_lens, tp)
    per_rank = [[t for t, r in enumerate(o) if r == rank] for rank in range(tp)]
    order = [t for rank in range(tp) for t in per_rank[rank]]  # tokens grouped by owner
    inverse = [0] * len(order)
    for pos, t in enumerate(order):
        inverse[t] = pos
    counts = [len(per_rank[r]) for r in range(tp)]
    return order, inverse, counts


def build_shard_query_meta(seq_lens_list, tp, rank):
    """Per-shard QUERY-side metadata for ShardQ. KV-side (block_table, seq_lens) stays full because each query
    attends the replicated full context; only the query tokens this rank owns are processed.
    Returns:
      gather_idx: global token indices this rank owns (for slot_mapping[gather_idx], positions[gather_idx], ...)
      q_start_loc: cumulative query_start_loc over this rank's owned tokens per request ([num_reqs+1] int)
      num_tokens: len(gather_idx)
    Assumes the step's tokens are concatenated per request in order (prefill)."""
    oc = chunk_owner(tp); two_tp = 2 * tp
    gather_idx = []
    q_start_loc = [0]
    base = 0
    for L in seq_lens_list:
        owned = 0
        for i in range(L):
            if oc[(i * two_tp) // L] == rank:
                gather_idx.append(base + i); owned += 1
        q_start_loc.append(q_start_loc[-1] + owned)
        base += L
    return gather_idx, q_start_loc, len(gather_idx)
