"""Shard prefill indexer rows over TP, including V4.1 candidate-block metadata."""
import os

import torch


_checked = set()


def prefill(q, kv, weights, starts, ends, candidates, candidate_write, output,
            topk, block_size, logits_fn, canonicalize, layer):
    from vllm.distributed import get_tp_group
    from vllm.model_executor.layers.sparse_attn_indexer import (
        _apply_candidate_mask, _select_candidate_blocks,
    )
    group = get_tp_group()
    rows = q.shape[0]
    world = group.world_size
    trace_dir = os.getenv('DSV4_KP_SHARDQ_TRACE')
    key = (str(layer), candidates is not None, candidate_write)
    if trace_dir and (key in _checked or torch.cuda.is_current_stream_capturing()):
        return False
    if world != 4 or rows < world or kv[0].shape[0] >= 2**24:
        return False

    def compute(qs, ws, ks, ke, cs):
        scores = logits_fn(qs, kv, ws, ks, ke)
        if cs is not None:
            if candidate_write:
                _select_candidate_blocks(scores, ks, ke, cs.shape[1], block_size, cs)
            else:
                _apply_candidate_mask(scores, ks, ke, cs, block_size)
        indices = torch.full((qs.shape[0], topk), -1, dtype=output.dtype, device=q.device)
        torch.ops._C.top_k_per_row_prefill(scores, ks, ke, indices, qs.shape[0],
                                           scores.stride(0), scores.stride(1), topk)
        canonicalize(indices)
        return indices

    # Contiguous disjoint ranges give rank-ordered gathers the original row order.
    width = (rows + world - 1) // world
    rank = group.rank_in_group
    span = slice(rank * width, min((rank + 1) * width, rows))
    local = q[span]
    local_candidates = None if candidates is None else candidates[span]
    results = torch.full((width, topk + (candidates.shape[1] if candidate_write and candidates is not None else 0)),
                         -1, dtype=torch.float32, device=q.device)
    trace_needed = bool(trace_dir)
    if trace_needed:
        from pathlib import Path
        folder = Path(trace_dir)
        folder.mkdir(exist_ok=True, parents=True)
        trace = dict(q=q.cpu(), weights=weights.cpu(), k=kv[0].cpu(), scale=kv[1].cpu(),
                     starts=starts.cpu(), ends=ends.cpu(), topk=topk, block_size=block_size,
                     candidates=None if candidates is None or candidate_write else candidates.cpu())
    if local.shape[0]:
        indices = compute(local, weights[span], starts[span], ends[span], local_candidates)
        results[:local.shape[0], :topk].copy_(indices)
        if candidates is not None and candidate_write:
            results[:local.shape[0], topk:].copy_(local_candidates)
    # All local positions and sentinel -1 are exactly representable in FP32.
    # This takes the same graph-safe gred gather as the other TP activations.
    gathered = group.all_gather(results, dim=0)[:rows]
    output.copy_(gathered[:, :topk])
    if candidates is not None and candidate_write:
        candidates.copy_(gathered[:, topk:])

    if key not in _checked and not torch.cuda.is_current_stream_capturing():
        reference_candidates = None if candidates is None else candidates.clone()
        reference = compute(q, weights, starts, ends, reference_candidates)
        if trace_needed:
            trace.update(owned=results.cpu(), gathered=output.cpu(), reference=reference.cpu(),
                         gathered_candidates=None if candidates is None else candidates.cpu(),
                         ref_candidates=None if reference_candidates is None else reference_candidates.cpu())
            torch.save(trace, folder / f'{layer}-write{int(candidate_write)}-r{rank}.pt')
            # Diagnostic output uses the original rank-local result on every rank.
            output.copy_(reference)
            if candidate_write and candidates is not None:
                candidates.copy_(reference_candidates)
            _checked.add(key)
            return True
        if not torch.equal(reference, output) or (
                candidates is not None and candidate_write and not torch.equal(reference_candidates, candidates)):
            raise RuntimeError(f'ShardQ differs from replicated indexer for {key}')
        _checked.add(key)
        if rank == 0:
            print(f'[kp-v41-shardq] exact layer={layer} rows={rows} keys={kv[0].shape[0]} candidates={key[1:]}',flush=True)
    return True
