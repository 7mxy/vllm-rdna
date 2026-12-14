"""CPU-only audit of post-startup, generation-scoped DFly2 serving receipts."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def audit(lines):
    serving = False
    iterations = defaultdict(dict)
    skips = {}
    requests = {}
    owners = set()
    captures = set()
    rejected = Counter()
    malformed = 0
    decoder = json.JSONDecoder()
    for line in lines:
        if 'Application startup complete.' in line:
            serving = True
        if not serving:
            continue
        for marker in ('DFLY2_ITER ', 'DFLY2_OWNER ', 'DFLY2_PROVENANCE ', 'DFLY2_SKIP '):
            if marker not in line:
                continue
            try:
                item, _ = decoder.raw_decode(line.split(marker, 1)[1])
                generation = item['generation']
            except (ValueError, KeyError):
                malformed += 1
                continue
            if marker == 'DFLY2_SKIP ':
                skips[generation] = item
            elif marker == 'DFLY2_OWNER ':
                owners.add((generation, item['owner']))
            elif marker == 'DFLY2_PROVENANCE ':
                if item['eligible']:
                    captures.add((generation, item['layer'], item['owner']))
                else:
                    rejected[item.get('reason', 'unspecified')] += 1
            else:
                iterations[generation][json.dumps(item, sort_keys=True)] = item
    emitted = accepted = full = partial = zero = 0
    longest = streak = 0
    active_rows = inactive_rows = 0
    speculative_rows = proposed = nonspec_emitted = 0
    row_acceptance = Counter()
    streaks = Counter()
    invalid_proposals = []
    missing_owner = []
    by_position = [0] * 5
    for generation, variants in sorted(iterations.items()):
        if len(variants) != 1:
            continue  # Never silently choose one TP rank's conflicting receipt.
        item = next(iter(variants.values()))
        for row, request_id in enumerate(item.get('request_ids', [])):
            request = requests.setdefault(request_id, dict(
                forwards=0, speculative_iterations=0, sampled_tokens=0,
                accepted_tokens=0, proposed_tokens=0, prefill_tokens=0, last=[]))
            sampled, reject = item['sampled'][row], item['rejected'][row]
            slots = max(0, sampled + reject - 1)
            request['forwards'] += 1
            request['speculative_iterations'] += slots > 0
            request['sampled_tokens'] += sampled
            request['accepted_tokens'] += max(0, sampled - 1) if slots else 0
            request['proposed_tokens'] += slots
            request['prefill_tokens'] += sampled if not slots else 0
            request['last'].append(dict(generation=generation, sampled=sampled,
                rejected=reject, anchor=item['anchors'][row], proposals=item['proposals'][row]))
            request['last'] = request['last'][-3:]
        for layer in (28, 32, 36):
            if (generation, layer, layer) not in captures or (generation, layer) not in owners:
                missing_owner.append([generation, layer])
        active_rows += sum(item['active'])
        inactive_rows += len(item['active']) - sum(item['active'])
        for row, (active, proposal) in enumerate(zip(item['active'], item['proposals'])):
            if active and any(token < 0 for token in proposal):
                invalid_proposals.append([generation, row])
        positive = False
        for sampled, reject in zip(item['sampled'], item['rejected']):
            emitted += sampled
            # A prefill emits one bonus; accepted prefix is sampled minus one.
            slots = max(0, sampled + reject - 1)
            n = max(0, sampled - 1) if slots else 0
            speculative_rows += slots > 0
            proposed += slots
            nonspec_emitted += sampled if not slots else 0
            if slots:
                row_acceptance[n] += 1
            accepted += n
            positive |= n > 0
            full += n == 5
            partial += 0 < n < 5
            zero += n == 0
            for slot in range(min(n, 5)):
                by_position[slot] += 1
        if not positive and streak:
            streaks[streak] += 1
        streak = streak + 1 if positive else 0
        longest = max(longest, streak)
    if streak:
        streaks[streak] += 1  # Last streak may still be in progress.
    return dict(
        scope='after API application startup; TP-identical receipts deduplicated',
        generations=len(iterations), first_generation=min(iterations, default=None),
        last_generation=max(iterations, default=None),
        conflicting_generations=[g for g, v in iterations.items() if len(v) != 1],
        emitted_tokens=emitted, accepted_prefix_tokens=accepted,
        speculative_request_iterations=speculative_rows,
        proposed_tokens_inferred_from_sampled_plus_rejected=proposed,
        non_speculative_emitted_tokens=nonspec_emitted,
        target_tokens_inferred=emitted - accepted,
        mean_accepted_per_speculative_request_iteration=accepted / speculative_rows if speculative_rows else None,
        mean_emitted_per_speculative_request_iteration=(emitted - nonspec_emitted) / speculative_rows if speculative_rows else None,
        accepted_prefix_length_distribution=dict(sorted(row_acceptance.items())),
        positive_acceptance_generation_streak_distribution=dict(sorted(streaks.items())),
        invalid_active_proposals=invalid_proposals,
        unlogged_iteration_generations=sorted({g for g, _ in owners} - iterations.keys()),
        skips=skips,
        unclassified_owner_generations=sorted({g for g, _ in owners} - iterations.keys() - skips.keys()),
        requests=requests,
        accepted_by_position=by_position,
        full_acceptance_rows=full, partial_acceptance_rows=partial,
        zero_acceptance_rows=zero, active_rows=active_rows, inactive_rows=inactive_rows,
        longest_consecutive_generations_with_acceptance=longest,
        missing_owner_or_capture=missing_owner,
        rejected_provenance_receipts=dict(rejected), malformed_receipts=malformed,
        limitations=['Eligibility receipt confirms publication identity/shape; row-level '
                      'identity masks are checked on-device but not included in this log.',
                      'Total sampled tokens include prefill bonuses; metric deltas and '
                      'request receipts remain authoritative for throughput/acceptance.'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    with args.log.open() as stream:
        result = audit(stream)
    text = json.dumps(result, indent=2)
    if args.out:
        with args.out.open('x') as stream:
            stream.write(text + '\n')
    print(text)
