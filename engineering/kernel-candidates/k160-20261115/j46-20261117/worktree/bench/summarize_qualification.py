"""Offline repeatability statistics; never issue requests or modify production."""
import json
import math
from pathlib import Path

root = Path('/opt/deepseek-v41/host/w4a8_runs/dsv4-k160-bf16-trace/qualification-20261022T2220Z')
records = json.loads((root / 'concurrency-responses.json').read_text())
assert len(records) == 48
repeats = []
for index in range(8):
    a, b = records[index]['result'], records[index + 8]['result']
    assert records[index]['prompt'] == records[index + 8]['prompt']
    divergence = next((i for i, (x, y) in enumerate(zip(a['tokens'], b['tokens'])) if x != y), None)
    prefix = len(a['tokens']) if divergence is None else divergence
    aligned_delta = [abs(x - y) for x, y in zip(a['lps'][:prefix], b['lps'][:prefix])]
    repeats.append({
        'prompt_index': index,
        'tokens_identical': a['tokens'] == b['tokens'],
        'text_identical': a['text'] == b['text'],
        'first_divergence_zero_based': divergence,
        'common_prefix_tokens': prefix,
        'max_selected_lp_delta_on_common_prefix': max(aligned_delta, default=None),
        'selected_lps_exact_on_identical_full_sequence': a['lps'] == b['lps'] if a['tokens'] == b['tokens'] else None,
    })
finite = all(math.isfinite(lp) for row in records for lp in row['result']['lps'])
top_finite = all(math.isfinite(lp) for row in records for top in row['result']['top'] for lp in top.values())
throughput = json.loads((root / 'short-decode.json').read_text())
baselines = {1: 11.76, 2: 21.02, 4: 38.70}
metrics = {
    'requests': len(records),
    'all_returned_selected_lps_finite': finite,
    'all_returned_top5_lps_finite': top_finite,
    'exact_solo_repeat_token_sequences': sum(x['tokens_identical'] for x in repeats),
    'solo_repeat_pairs': repeats,
    'throughput': [{
        **row, 'reported_baseline_tok_s': baselines[row['concurrency']],
        'delta_percent_vs_reported_baseline': 100 * (row['aggregate_tokens_per_second'] / baselines[row['concurrency']] - 1),
    } for row in throughput],
    'qualification': 'HOLD: first concurrency pass failed; second pass and retrieval not run',
}
print(json.dumps(metrics, indent=2))
