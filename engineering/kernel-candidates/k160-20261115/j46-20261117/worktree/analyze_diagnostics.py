"""Compare natural greedy traces at the FIRST differing accepted token."""
import json
from pathlib import Path

from analyze_campaign import first_difference, trace_summary

HERE = Path(__file__).parent
ROOT = Path('/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-recovery-20261027/fast-correct-dspark-20261104')


def events(arm):
    output = []
    for file in (ROOT / ('diag-' + arm) / 'traces').glob('verification-*.jsonl'):
        for line in file.read_text().splitlines():
            row = json.loads(line)
            if row['event'] == 'target_verification':
                for entry in row['records']:
                    output.append(dict(time_ns=row['time_ns'], **entry))
    return output


def decision_at(records, result, position):
    for record in records:
        if result['start_ns'] <= record['time_ns'] <= result['end_ns']:
            for offset, logical_position in enumerate(record['input_positions']):
                # Input position p produces output at p+1.
                if logical_position == position:
                    return dict(logical_input_position=logical_position,
                        target_argmax=record['target_argmax_ids'][offset],
                        target_top2_values=record['target_top2_values'][offset],
                        target_top2_ids=record['target_top2_ids'][offset],
                        verification_width=len(record['input_positions']),
                        offset_in_verification=offset,
                        accepted_output_ids=record['accepted_output_ids'])
    return None


def main():
    data = {arm: json.loads((ROOT / ('diag-' + arm) / 'diagnostic-outputs.json').read_text()) for arm in ('B', 'C')}
    traces = {arm: events(arm) for arm in ('B', 'C')}
    comparisons = []
    for b, c in zip(data['B'][:2], data['C'][:2]):
        assert b['prompt_ids'] == c['prompt_ids']
        left, right = b['result'], c['result']
        divergence = first_difference(left['token_ids'], right['token_ids'])
        item = dict(prompt_index=b['prompt_index'], first_difference=divergence)
        if divergence is not None:
            p = len(b['prompt_ids']) - 1 + divergence['index']
            item['B_decision'] = decision_at(traces['B'], left, p)
            item['C_decision'] = decision_at(traces['C'], right, p)
            if item['B_decision'] and item['C_decision']:
                bd, cd = item['B_decision'], item['C_decision']
                item['both_follow_own_target'] = (bd['target_argmax'] == divergence['left'] and cd['target_argmax'] == divergence['right'])
                item['classification'] = ('different target decisions under the same accepted-token prefix; '
                    'C acceptance follows its own target, but kernel arithmetic versus speculative KV-state cause '
                    'is NOT resolved by this trace alone')
        comparisons.append(item)
    report = dict(single_request_first_divergences=comparisons,
        acceptance={arm: {k: v for k, v in trace_summary(ROOT / ('diag-' + arm) / 'traces').items() if k not in ('records',)} for arm in ('B', 'C')},
        performance={arm: json.loads((ROOT / ('diag-' + arm) / 'short-summary.json').read_text())['throughput'] for arm in ('B', 'C')},
        physical_KV_equivalence='NOT TESTED; logical snapshots only',
        model_determinism='NOT ESTABLISHED')
    output_count = 0
    for row in data['C']:
        results = row['results'] if row['kind'] == 'concurrent4' else [row['result']]
        output_count += sum(len(result['token_ids']) for result in results)
    report['observed_work'] = dict(
        emitted_accepted_tokens=output_count,
        B_target_sampler_calls=report['acceptance']['B']['verification_calls'],
        C_target_verification_sampler_calls=report['acceptance']['C']['verification_calls'],
        C_verification_calls_per_emitted_token=report['acceptance']['C']['verification_calls']/output_count,
        C_emitted_tokens_per_global_verification_call=output_count/report['acceptance']['C']['verification_calls'],
        internal_draft_acceptance_rate=report['acceptance']['C']['accepted_drafts']/report['acceptance']['C']['proposed'],
        warning='Sampler-function calls are measured, not independent GPU kernel-forward launches; batched requests and terminal truncation make global ratios different from request-local acceptance length. No draft tokens are counted as emitted output.')
    for c in ('1', '4'):
        report.setdefault('width3_gain_percent', {})[c] = (report['performance']['C'][c]/report['performance']['B'][c]-1)*100
    print(json.dumps(report, indent=2))
    (HERE / 'local-evidence/diagnostic-analysis.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
