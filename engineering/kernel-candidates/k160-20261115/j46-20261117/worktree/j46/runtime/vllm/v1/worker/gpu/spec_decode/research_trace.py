"""Bounded, opt-in diagnostic trace. Never enable in throughput runs."""
import json
import os
from pathlib import Path
import time

import torch

_records = 0


def record_verification(directory, logits, drafts, positions, cu, mapping, sampled, counts):
    global _records
    if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
        return
    root = Path(directory)
    if not (root / 'enabled').exists() or _records >= 512:
        return
    decisions = logits.argmax(-1).detach().cpu().tolist()
    top_values, top_ids = logits.topk(2, dim=-1)
    top_values = top_values.detach().cpu().tolist()
    top_ids = top_ids.detach().cpu().tolist()
    proposals = drafts.detach().cpu().tolist()
    positions = positions.detach().cpu().tolist()
    boundaries = cu.detach().cpu().tolist()
    request_slots = mapping.detach().cpu().tolist()
    output = sampled.detach().cpu().tolist()
    counts = counts.detach().cpu().tolist()
    rows = []
    for req, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
        n = int(counts[req])
        width = end - start - 1
        rows.append(dict(request_slot=request_slots[req],
            input_positions=positions[start:end],
            input_token_ids=proposals[start:end],
            proposed_ids=proposals[start + 1:end],
            target_argmax_ids=decisions[start:end],
            target_top2_values=top_values[start:end], target_top2_ids=top_ids[start:end],
            accepted_output_ids=output[req][:n],
            accepted_drafts=max(0, n - 1), num_output=n,
            rejection_position=(n - 1 if n <= width else None),
            fallback_or_bonus=(output[req][n - 1] if n else None)))
    path = root / ('verification-%d.jsonl' % os.getpid())
    if path.exists() and path.stat().st_size > 10 * 1024**2:
        raise RuntimeError('Research trace size bound exceeded')
    with path.open('a') as stream:
        stream.write(json.dumps(dict(event='target_verification',
            time_ns=time.monotonic_ns(), records=rows)) + '\n')
    _records += 1


def snapshot_commit_before(directory, mapping, computed, total):
    if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
        return None
    if not (Path(directory) / 'enabled').exists() or _records >= 512:
        return None
    slots = mapping.detach().cpu().tolist()
    indices = torch.tensor([max(0, slot) for slot in slots], device=computed.device, dtype=torch.long)
    return dict(computed=computed[indices].detach().cpu().tolist(),
                total=total[indices].detach().cpu().tolist())


def record_commit(directory, mapping, computed, counts, rejected, cu, total, before):
    if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
        return
    root = Path(directory)
    if not (root / 'enabled').exists() or _records >= 512:
        return
    slots = mapping.detach().cpu().tolist()
    valid_slots = [max(0, slot) for slot in slots]
    selected = torch.tensor(valid_slots, device=computed.device, dtype=torch.long)
    committed = computed[selected].detach().cpu().tolist()
    lengths = total[selected].detach().cpu().tolist()
    counts = counts.detach().cpu().tolist()
    rejected = rejected.detach().cpu().tolist()
    boundaries = cu.detach().cpu().tolist() if cu is not None else [0] * (len(slots) + 1)
    rows = [dict(request_slot=slot, committed_kv_length=committed[i],
        accepted_history_length=lengths[i], num_output=counts[i],
        rejected_speculative_positions=rejected[i],
        query_length=boundaries[i + 1] - boundaries[i],
        prior_committed_kv_length=before['computed'][i] if before is not None else None,
        prior_accepted_history_length=before['total'][i] if before is not None else None)
        for i, slot in enumerate(slots) if slot >= 0]
    path = root / ('verification-%d.jsonl' % os.getpid())
    if path.exists() and path.stat().st_size > 10 * 1024**2:
        raise RuntimeError('Research commit trace size bound exceeded')
    with path.open('a') as stream:
        stream.write(json.dumps(dict(event='kv_logical_commit',
            time_ns=time.monotonic_ns(), records=rows)) + '\n')
