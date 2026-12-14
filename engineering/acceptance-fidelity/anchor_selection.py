"""Compare anchor policies without changing predictions or continuation."""
import torch


def leading(correctness):
    return next((i for i, value in enumerate(correctness) if not value), len(correctness))


def simulate_greedy(ids, prompt_len, rows, *, depth, max_new_tokens,
                    eos_token_ids=(), ignore_eos=False):
    """Exact acceptance-driven accounting on a fixed greedy target continuation.

    rows maps absolute anchor positions to teacher-forced correctness vectors.
    Causal prefix equivalence is a prerequisite. Tail rows must be scored, not
    interpolated; only genuinely available continuation labels are inspected.
    The first target token is emitted by prefill. Each subsequent iteration emits
    accepted draft tokens followed by one target token, clipped by EOS/limits.
    """
    ids = [int(x) for x in ids]
    if depth not in (1,3,5) or not 0 <= prompt_len < len(ids) or max_new_tokens < 0:
        raise ValueError('invalid simulation bounds')
    stop = min(len(ids), prompt_len + max_new_tokens)
    eos = set(eos_token_ids)
    visited, iterations, emitted = [], [], []
    accepted_total, target_total = 0, 0
    if stop == prompt_len:
        return dict(depth=depth, visited_anchors=[], iterations=[], iteration_count=0,
                    accepted_draft_tokens=0, emitted_tokens=0, emitted_token_ids=[],
                    target_tokens=0, prefill_emitted=0, stop_reason='output_limit')
    anchor = prompt_len
    emitted.append(ids[anchor])
    target_total = 1
    reason = 'output_limit' if stop < len(ids) else 'captured_output_limit'
    if not ignore_eos and ids[anchor] in eos:
        reason = 'eos'
    else:
        while anchor + 1 < stop:
            available = min(depth, len(ids)-1-anchor)
            if anchor not in rows or len(rows[anchor]) < available:
                raise ValueError(f'missing scored tail anchor {anchor}; do not invent acceptance')
            accepted = leading(rows[anchor][:available])
            # Include a bonus only if another captured target position exists.
            positions = list(range(anchor+1, min(anchor+accepted+2, len(ids))))
            accepted_emitted, bonus_emitted, token_ids = [], [], []
            ended = False
            for index, position in enumerate(positions):
                if position >= stop:
                    break
                token = ids[position]
                emitted.append(token)
                token_ids.append(token)
                if index < accepted:
                    accepted_emitted.append(token)
                    accepted_total += 1
                else:
                    bonus_emitted.append(token)
                    target_total += 1
                if not ignore_eos and token in eos:
                    reason, ended = 'eos', True
                    break
            visited.append(anchor)
            iterations.append(dict(anchor=anchor, fixed_depth=depth,
                available_verification_depth=available, accepted_prefix_available=accepted,
                accepted_draft_tokens=len(accepted_emitted), emitted_tokens=len(token_ids),
                draft_token_ids=accepted_emitted, additional_target_token_ids=bonus_emitted,
                emitted_token_ids=token_ids, next_anchor_unclipped=anchor+accepted+1))
            if ended or len(emitted) >= stop-prompt_len:
                break
            anchor += accepted+1
    return dict(depth=depth, visited_anchors=visited, iterations=iterations,
        iteration_count=len(iterations), accepted_draft_tokens=accepted_total,
        accepted_draft_tokens_emitted=accepted_total,
        verifier_accepted_prefix_total_available=sum(row['accepted_prefix_available'] for row in iterations),
        scored_proposal_tokens=sum(row['available_verification_depth'] for row in iterations),
        fixed_depth_proposal_budget=depth*len(iterations),
        capture_truncated_verification_iterations=[i for i,row in enumerate(iterations)
                                                   if row['available_verification_depth'] < depth],
        emitted_tokens=len(emitted), emitted_token_ids=emitted, target_tokens=target_total,
        prefill_emitted=1, stop_reason=reason, max_new_tokens=max_new_tokens,
        ignore_eos=ignore_eos, eos_token_ids=sorted(eos),
        accepted_count_semantics='accepted_draft_tokens counts actually emitted accepted drafts after EOS/output clipping; verifier prefix total covers available captured labels only.',
        mean_emitted_per_decode_iteration=(len(emitted)-1)/len(iterations) if iterations else None)


def offline_policy(anchors, rows, depth):
    lengths = [leading(rows[a][:depth]) for a in anchors]
    if any(len(rows[a]) < depth for a in anchors):
        raise ValueError('offline policy lacks full-depth target labels')
    return dict(anchors=list(anchors), evaluated_windows=len(anchors),
        accepted_draft_tokens=sum(lengths), hypothetical_emitted_tokens=sum(lengths)+len(anchors),
        mean_emitted_length=1+sum(lengths)/len(anchors), accepted_prefixes=lengths,
        accounting='Overlapping independent windows; totals are not distinct emitted continuation tokens.')


def compare_policies(anchors, correctness):
    anchors = torch.as_tensor(anchors, dtype=torch.long)
    correctness = torch.as_tensor(correctness, dtype=torch.bool)
    if anchors.ndim != 1 or correctness.ndim != 2 or len(anchors) != len(correctness):
        raise ValueError('expected anchors [N], correctness [N, depth]')
    if not len(anchors) or not torch.equal(anchors, torch.arange(int(anchors[0]), int(anchors[-1])+1)):
        raise ValueError('all eligible contiguous anchors are required; do not interpolate stride-two data')
    lengths = 1 + correctness.int().cumprod(1).sum(1)
    selected = []
    row = 0
    while row < len(anchors):
        selected.append(row)
        row += int(lengths[row])
    all_mean = float(lengths.float().mean())
    sequential_mean = float(lengths[selected].float().mean())
    return dict(first_anchor=int(anchors[0]), stop_anchor_exclusive=int(anchors[-1])+1,
        depth=correctness.shape[1], all_eligible_count=len(anchors),
        sequential_count=len(selected), sequential_anchors=anchors[selected].tolist(),
        all_eligible_mean_emitted_length=all_mean,
        sequential_mean_emitted_length=sequential_mean,
        anchor_selection_delta_sequential_minus_overlapping=sequential_mean-all_mean,
        boundary_rule='Both policies require complete depth labels; no extrapolation past final eligible anchor.',
        sequential_lengths=lengths[selected].tolist())
