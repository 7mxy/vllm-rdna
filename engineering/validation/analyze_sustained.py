"""Offline analysis of P0 timelines; content silence is not token silence."""
import argparse
from collections import defaultdict
import json
from pathlib import Path


def analyze(report):
    rows = []
    rates = defaultdict(list)
    hashes = defaultdict(lambda: defaultdict(list))
    gaps = []
    for stage in report['stages']:
        if stage.get('state') != 'complete':
            continue
        c = stage['concurrency']
        rates[c].append(stage)
        events = sorted((r['start_monotonic']+e['offset_seconds'], r['prompt_index'])
                        for r in stage['requests'] for e in r['chunk_timeline'])
        global_gap = max((b[0]-a[0] for a, b in zip(events, events[1:])), default=0)
        for request in stage['requests']:
            p = request['prompt_index']
            hashes[c][p].append(request['text_sha256'])
            timeline = request['chunk_timeline']
            for a, b in zip(timeline, timeline[1:]):
                duration = b['offset_seconds']-a['offset_seconds']
                if duration < .5:
                    continue
                begin = request['start_monotonic']+a['offset_seconds']
                end = request['start_monotonic']+b['offset_seconds']
                gaps.append(dict(repeat=stage['repeat'], concurrency=c, prompt_index=p,
                    gap_seconds=duration, begin_monotonic=begin, end_monotonic=end,
                    following_chunk_chars=b['chars'],
                    other_response_content_events=sum(begin < t < end and peer != p for t, peer in events)))
        drafted = stage['drafted_tokens']
        rows.append(dict(repeat=stage['repeat'], concurrency=c,
            aggregate_tokens_per_second=stage['aggregate_tokens_per_second'],
            mean_ttft_seconds=stage['mean_ttft_seconds'],
            max_content_gap_seconds=stage['max_content_chunk_gap_seconds'],
            max_global_content_silence_seconds=global_gap,
            draft_acceptance=stage['accepted_tokens']/drafted if drafted else None,
            other_generation_detected=stage['other_generation_detected']))
    combined = {}
    for c, stages in rates.items():
        combined[c] = dict(aggregate_tokens_per_second=sum(s['tokens'] for s in stages)/sum(s['seconds'] for s in stages),
            repeat_rates=[s['aggregate_tokens_per_second'] for s in stages],
            same_text_all_repeats=sum(len(set(values)) == 1 for values in hashes[c].values()),
            prompt_count=len(hashes[c]))
    return dict(status=report['state'], stages=rows, combined=combined,
        longest_content_gaps=sorted(gaps, key=lambda g: g['gap_seconds'], reverse=True)[:30],
        qualification='Content arrival gaps only. Token IDs and empty-text SSE events were not recorded; '
                      'silent/special tokens, output buffering and compute stalls are not distinguished.',
        next_discriminating_action='Repeat the offending prompts with return_token_ids=true, recording ALL SSE choices including empty text; '
                                   'compare token-event gaps to content gaps before blaming cache/collectives.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(json.loads(args.input.read_text()))
    args.out.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(combined=result['combined'], longest_gaps=result['longest_content_gaps'][:8]), indent=2))
