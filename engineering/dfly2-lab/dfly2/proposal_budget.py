"""Lab PIECEWISE admission before scheduling, not FULL graph compaction."""
import torch


def pick_with_probability(processor, head, hidden, gather):
    # Same projection, masking, local tie break and shard order as get_top_tokens.
    logits = processor._apply_head(head, hidden, None)
    if processor.soft_cap is not None:
        logits = torch.tanh(logits / processor.soft_cap) * processor.soft_cap
    if processor.scale != 1.0:
        logits = logits * processor.scale
    processor._mask_outside_vocab(logits, head)
    value, index = logits.max(-1)
    index = index + head.shard_indices.org_vocab_start_index
    stats = torch.stack((value.float(), index.float(), torch.logsumexp(logits.float(), -1)), -1)
    ranks = gather(stats, dim=-1).reshape(hidden.shape[0], head.tp_size, 3)
    best, rank = ranks[:, :, 0].max(-1)
    token = ranks[:, :, 1].gather(1, rank[:, None]).flatten().long()
    prob = (best - torch.logsumexp(ranks[:, :, 2], -1)).exp()
    return token, torch.nan_to_num(prob, nan=0.).clamp_(0, 1)


def make_manager(states, sizes):
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import AdaptiveVerificationManager
    # Scratch only: never overwrite the verifier's live query_start_loc.
    starts = torch.empty(states.max_num_reqs + 1, dtype=torch.int32, device=states.device)
    mgr = AdaptiveVerificationManager(states, starts, 1, states.max_num_reqs * 6)
    mgr._cudagraph_limit = max(sizes)
    # Explicit bootstrap estimates, NOT measured graph costs. Replace with
    # matched curves before evaluating policy quality. No new budget policy.
    mgr.set_cost_curves([(1, 54.), (4, 54.)], [(n, 62.6 + 2.8*n) for n in sorted(sizes)])
    return mgr


def admit(manager, batch, probs, tokens):
    """Rank the next decode batch; publish exact prefix lengths to sync scheduler."""
    ids = batch.req_ids
    manager.record_confidences(probs, batch)
    # Deliberate host boundary in the experimental arm. Unlike FULL mode,
    # CPU metadata must agree exactly with the GPU for sparse attention.
    capacities = (tokens >= 0).cumprod(1).sum(1).tolist()
    drafts = {req: range(n) for req, n in zip(ids, capacities, strict=True)}
    manager.get_num_tokens({req: len(row)+1 for req, row in drafts.items()}, drafts)
    cu, _, _, _ = manager.reallocate_drafts(ids, batch.idx_mapping)
    counts = cu.diff() - 1
    tokens.masked_fill_(torch.arange(tokens.shape[1], device=tokens.device) >= counts[:, None], -1)
    return counts.tolist()
