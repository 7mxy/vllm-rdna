"""Offline token-sequence control checks; no floating-point equivalence claim."""
import argparse
from collections import defaultdict
import json
from pathlib import Path


def first_difference(a, b):
    return next((i for i, pair in enumerate(zip(a, b)) if pair[0] != pair[1]),
                None if len(a) == len(b) else min(len(a), len(b)))


def analyze(report):
    groups = defaultdict(list)
    runs = {}
    for stage in report['stages']:
        if stage['state'] != 'complete':
            continue
        c = stage['concurrency']
        groups[c].append(stage)
        for request in stage['requests']:
            runs[(stage['repeat'], c, request['prompt_index'])] = request
    comparisons = []
    for (repeat, c, prompt), request in sorted(runs.items()):
        reference = runs.get((1, c, prompt))
        solo = runs.get((1, 1, prompt))
        if repeat > 1 and reference:
            comparisons.append(dict(kind='same_concurrency_repeat', repeat=repeat,
                concurrency=c, prompt_index=prompt,
                first_different_token=first_difference(reference['generated_token_ids'], request['generated_token_ids'])))
        if c > 1 and solo:
            comparisons.append(dict(kind='versus_first_solo', repeat=repeat,
                concurrency=c, prompt_index=prompt,
                first_different_token=first_difference(solo['generated_token_ids'], request['generated_token_ids'])))
    summary = {}
    for c, stages in groups.items():
        same = [item for item in comparisons if item['kind'] == 'same_concurrency_repeat' and item['concurrency'] == c]
        solo = [item for item in comparisons if item['kind'] == 'versus_first_solo' and item['concurrency'] == c]
        summary[c] = dict(tokens=sum(s['tokens'] for s in stages),
            seconds=sum(s['seconds'] for s in stages),
            aggregate_tokens_per_second=sum(s['tokens'] for s in stages)/sum(s['seconds'] for s in stages),
            repeat_rates=[s['aggregate_tokens_per_second'] for s in stages],
            token_identical_repeat_count=sum(item['first_different_token'] is None for item in same),
            repeat_comparisons=len(same),
            token_identical_solo_count=sum(item['first_different_token'] is None for item in solo),
            solo_comparisons=len(solo))
    return dict(status=report['state'], summary=summary, comparisons=comparisons,
                token_exact_gate='fail' if any(item['first_different_token'] is not None for item in comparisons) else 'pass_for_measured_cases_only',
                numerical_tensor_gate='not_measured',
                caveat='Two same-boot repeats; token equality is not logprob/tensor bitwise equality. '
                       'No fresh-boot ABBA or full quality/stability gate has run.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(json.loads(args.input.read_text()))
    args.out.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(summary=result['summary'], token_exact_gate=result['token_exact_gate'],
        first_mismatches=[item for item in result['comparisons'] if item['first_different_token'] is not None][:10]), indent=2))
