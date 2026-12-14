"""ShardQ indexer metadata narrowing + top-k scatter (the crux, stage 2).

Key fact from vllm/v1/attention/backends/mla/indexer.py (BuildPrefillChunkMetadataKernel):
  cu_seqlen_ks[row] = row_start(req)                      # K-buffer start for the row's request
  cu_seqlen_ke[row] = row_start(req) + (start_pos+1+off)//C  # causal compressed ctx length for THIS row
Both are per-row and depend ONLY on the row's own absolute position + its request — independent of which
other query rows are processed. => Token-sharding the query rows needs NO recompute of ks/ke: just
index_select the owned rows. Only cu_seq_lens (per-request cumulative QUERY length) is rebuilt from the
owned-row counts per request. token_to_seq indexes the (replicated, full) compressed-K buffer, so it is
NOT narrowed. The indexer then computes top-k for exactly the owned rows; scatter puts those rows back
to their global positions. Bitwise-exact because each row's top-k is independent of the others.

This module is pure index math (torch), CPU-unit-testable without a GPU. Zigzag owner map reused from
kp_shardq.build_shard_query_meta / owners_for_seqlens.
"""
import torch
import kp_shardq


# ---------------------------------------------------------------------------
# Per-chunk round-robin sharding for the LIVE indexer path (sparse_attn_indexer.py chunk loop).
# The indexer processes each prefill chunk's rows [token_start:token_end] and writes
# topk_indices_buffer[token_start:token_end]. We shard those rows round-robin by GLOBAL position
# (owner(g) = g % tp): stateless (no per-request seq_lens), complete+disjoint, and balances causal cost
# (each rank gets every tp-th row, spread across positions). kp_a2a all-gather needs EQUAL per-rank
# counts, so each rank's owned rows are padded up to ceil(chunk_len/tp) with a pad slot (duplicate last
# real row; its gathered output is discarded by the scatter map).
# ---------------------------------------------------------------------------
def chunk_rr_plan(chunk_len, token_start, tp):
    """Returns per-rank owned LOCAL row indices (into the chunk), padded to equal length, plus the
    scatter map. owner(local i) = (token_start + i) % tp.
      owned[r]       : LongTensor[P]  local row idx this rank computes (P = ceil(chunk_len/tp)); real
                       entries first, then pad entries set to the rank's last real row (compute is cheap,
                       result discarded).
      valid[r]       : BoolTensor[P]  True for real rows, False for pad.
      dest[r]        : LongTensor[P]  local chunk row each owned slot writes back to (pad -> 0, masked).
      P              : int            padded per-rank count.
    """
    P = (chunk_len + tp - 1) // tp
    owned, valid, dest = [], [], []
    for r in range(tp):
        rows = [i for i in range(chunk_len) if (token_start + i) % tp == r]
        v = [True] * len(rows)
        d = list(rows)
        while len(rows) < P:            # pad
            rows.append(rows[-1] if rows else 0); v.append(False); d.append(0)
        owned.append(torch.tensor(rows, dtype=torch.long))
        valid.append(torch.tensor(v, dtype=torch.bool))
        dest.append(torch.tensor(d, dtype=torch.long))
    return dict(owned=owned, valid=valid, dest=dest, P=P)


def scatter_topk_rr(per_rank_topk, plan, chunk_len, topk_cols, device=None, pad_value=-1):
    """Reassemble [chunk_len, topk_cols] from each rank's padded owned-row top-k (all-gather already done).
    per_rank_topk[r]: [P, topk_cols]. Writes only valid (non-pad) rows to their dest local chunk row."""
    dev = device or per_rank_topk[0].device
    out = torch.full((chunk_len, topk_cols), pad_value, dtype=per_rank_topk[0].dtype, device=dev)
    for r in range(len(per_rank_topk)):
        v = plan['valid'][r].to(dev); d = plan['dest'][r].to(dev)
        out[d[v]] = per_rank_topk[r].to(dev)[v]
    return out


def narrow_indexer_chunk(cu_seqlen_ks, cu_seqlen_ke, seq_lens_list, tp, rank):
    """Narrow a prefill chunk's per-row indexer metadata to the rows `rank` owns.

    cu_seqlen_ks, cu_seqlen_ke: [num_query_rows] int tensors (per-row causal K bounds), in the chunk's
       global row order (requests concatenated, each of length seq_lens_list[r]).
    Returns: dict with
       gather_idx:      LongTensor[num_owned]  global row indices this rank owns (ascending)
       ks, ke:          owned-row-ordered per-row bounds (index_select) -> feed the indexer
       cu_seq_lens:     LongTensor[num_reqs+1]  cumulative owned-row count per request (query_start_loc)
       num_owned:       int
    """
    total = sum(seq_lens_list)
    assert cu_seqlen_ks.shape[0] == total, (cu_seqlen_ks.shape, total)
    gather_idx, q_start_loc, num_owned = kp_shardq.build_shard_query_meta(seq_lens_list, tp, rank)
    gi = torch.as_tensor(gather_idx, dtype=torch.long)
    return dict(
        gather_idx=gi,
        ks=cu_seqlen_ks.index_select(0, gi),
        ke=cu_seqlen_ke.index_select(0, gi),
        cu_seq_lens=torch.as_tensor(q_start_loc, dtype=torch.long),
        num_owned=num_owned,
    )


def scatter_topk(per_rank_topk, seq_lens_list, tp, topk_cols, device=None, pad_value=-1):
    """Reassemble the full [total, topk] index buffer from each rank's owned-row top-k outputs.

    per_rank_topk[r]: [num_owned_by_r, topk_cols] tensor of the top-k indices rank r computed for its rows,
       in that rank's ascending gather_idx order (same order narrow_indexer_chunk returns).
    Returns: [total, topk_cols] with row t filled from the rank that owns t. Exact inverse of the shard.
    """
    total = sum(seq_lens_list)
    dtype = per_rank_topk[0].dtype
    dev = device or per_rank_topk[0].device
    out = torch.full((total, topk_cols), pad_value, dtype=dtype, device=dev)
    for r in range(tp):
        gi, _, _ = kp_shardq.build_shard_query_meta(seq_lens_list, tp, r)
        if len(gi):
            out[torch.as_tensor(gi, dtype=torch.long, device=dev)] = per_rank_topk[r].to(dev)
    return out


# ---------------------------------------------------------------------------
def _test():
    torch.manual_seed(0)
    for tp in (2, 4):
        for seq_lens_list in ([48], [32, 64], [40, 24, 56], [16, 16, 16, 16], [120, 8, 200]):
            total = sum(seq_lens_list)
            # synth per-row ks/ke exactly as the kernel would: ks=row_start(req); ke=row_start+(start_pos+1+off)//C
            C = 4
            ks = torch.empty(total, dtype=torch.int64)
            ke = torch.empty(total, dtype=torch.int64)
            base = 0
            row_start = 0
            for L in seq_lens_list:
                for off in range(L):
                    ks[base + off] = row_start
                    ke[base + off] = row_start + (0 + 1 + off) // C  # start_pos=0 (full prefill)
                base += L
                row_start += (L + C - 1) // C  # compressed len of this request
            # full-ref top-k (synthetic): make row t's "top-k" a function of its own ks/ke so we can check
            # that sharded-compute + scatter reproduces it exactly
            topk_cols = 8
            full = torch.stack([torch.arange(topk_cols) + (ks[t].item() * 1000 + ke[t].item())
                                for t in range(total)])
            # shard: each rank narrows, "computes" top-k for its owned rows (same synthetic fn), scatter back
            per_rank = []
            seen = []
            for r in range(tp):
                nm = narrow_indexer_chunk(ks, ke, seq_lens_list, tp, r)
                gi = nm['gather_idx']; seen.append(gi)
                # ks/ke narrow must equal index_select
                assert torch.equal(nm['ks'], ks.index_select(0, gi))
                assert torch.equal(nm['ke'], ke.index_select(0, gi))
                # cu_seq_lens must be cumulative owned counts per request
                oc = kp_shardq.owners_for_seqlens(seq_lens_list, tp)
                base = 0; expect = [0]
                for L in seq_lens_list:
                    cnt = sum(1 for i in range(L) if oc[base + i] == r); expect.append(expect[-1] + cnt); base += L
                assert nm['cu_seq_lens'].tolist() == expect, (nm['cu_seq_lens'].tolist(), expect)
                # "compute" top-k for owned rows using each row's own ks/ke (independent per row)
                tk = torch.stack([torch.arange(topk_cols) + (nm['ks'][i].item() * 1000 + nm['ke'][i].item())
                                  for i in range(nm['num_owned'])]) if nm['num_owned'] else torch.empty(0, topk_cols, dtype=torch.int64)
                per_rank.append(tk)
            # coverage: disjoint + complete
            allrows = torch.cat(seen).sort().values
            assert torch.equal(allrows, torch.arange(total)), (allrows.tolist(), total)
            # scatter back == full reference (bitwise)
            got = scatter_topk(per_rank, seq_lens_list, tp, topk_cols)
            assert torch.equal(got, full), (tp, seq_lens_list)
    print("kp_shardq_meta: ALL TESTS PASS (narrow+scatter exact, coverage complete, cu_seq_lens correct)")


def _test_rr():
    for tp in (2, 4):
        for chunk_len in (1, 7, 512, 1024, 1023, 777):
            for token_start in (0, 1, 3, 500):
                plan = chunk_rr_plan(chunk_len, token_start, tp)
                P = plan['P']
                # coverage: every real row owned exactly once, by owner(g)=g%tp
                seen = {}
                for r in range(tp):
                    v = plan['valid'][r]; d = plan['dest'][r]
                    for i in range(P):
                        if v[i]:
                            row = d[i].item()
                            assert (token_start + row) % tp == r, (token_start, row, r)
                            assert row not in seen, row
                            seen[row] = r
                assert len(seen) == chunk_len, (len(seen), chunk_len)
                # all ranks padded to equal length (kp_a2a requirement)
                assert all(plan['valid'][r].shape[0] == P for r in range(tp))
                # scatter round-trip: synthetic per-row topk = fn(row), compute on owned rows, scatter back == full
                topk_cols = 8
                full = torch.stack([torch.arange(topk_cols) + (token_start + t) * 37 for t in range(chunk_len)])
                per_rank = []
                for r in range(tp):
                    owned = plan['owned'][r]
                    tk = torch.stack([torch.arange(topk_cols) + (token_start + owned[i].item()) * 37
                                      for i in range(P)])  # includes pad rows (discarded by scatter)
                    per_rank.append(tk)
                got = scatter_topk_rr(per_rank, plan, chunk_len, topk_cols)
                assert torch.equal(got, full), (tp, chunk_len, token_start)
    print("kp_shardq_meta RR: ALL TESTS PASS (round-robin coverage, equal padding, scatter exact)")


if __name__ == '__main__':
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    _test()
    _test_rr()
