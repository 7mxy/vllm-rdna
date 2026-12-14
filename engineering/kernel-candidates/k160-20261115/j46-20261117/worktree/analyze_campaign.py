"""Compact evidence summaries, exact token divergences and trace invariants."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HANDOFF = Path('/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-recovery-20261027/fast-correct-dspark-20261104')


def first_difference(a, b):
    for index, (left, right) in enumerate(zip(a, b)):
        if left != right:
            return dict(index=index, left=left, right=right,
                        shared_prefix_sha256=hashlib.sha256(json.dumps(a[:index]).encode()).hexdigest())
    return None if len(a) == len(b) else dict(index=min(len(a), len(b)), length_mismatch=[len(a), len(b)])


def short_summary():
    data = {}
    for label in ('A', 'B', 'C'):
        path = HANDOFF / ('short-' + label) / 'short-summary.json'
        if path.exists():
            data[label] = json.loads(path.read_text())
    report = dict(arms={label: {key: record[key] for key in
        ('width', 'throughput', 'c1_distinct_sequences', 'sampled_peak_memory')}
        for label, record in data.items()}, comparisons={})
    for left, right in [('A', 'B'), ('B', 'C')]:
        if left not in data or right not in data:
            continue
        differences = []
        for lrow, rrow in zip(data[left]['results'], data[right]['results']):
            assert (lrow['repeat'], lrow['concurrency']) == (rrow['repeat'], rrow['concurrency'])
            for request, (a, b) in enumerate(zip(lrow['requests'], rrow['requests'])):
                assert a['prompt_sha256'] == b['prompt_sha256']
                divergence = first_difference(a['token_ids'], b['token_ids'])
                differences.append(dict(repeat=lrow['repeat'], concurrency=lrow['concurrency'],
                    request=request, first_difference=divergence))
        report['comparisons'][left + '-' + right] = dict(
            output_comparisons=len(differences), differing_sequences=sum(r['first_difference'] is not None for r in differences),
            throughput_ratio={c: data[right]['throughput'][c]/data[left]['throughput'][c] for c in ('1', '4')},
            differences=differences)
    return report


def trace_summary(path):
    records, commits, failed = [], [], []
    verification_calls = 0
    for file in path.glob('verification-*.jsonl'):
        for line in file.read_text().splitlines():
            event = json.loads(line)
            verification_calls += int(event['event'] == 'target_verification')
            for row in event['records']:
                if event['event'] == 'target_verification':
                    decisions = row['target_argmax_ids']
                    outputs = row['accepted_output_ids']
                    drafts = row['proposed_ids']
                    n = row['accepted_drafts']
                    # Includes fallback/bonus: every emitted token must equal the
                    # appropriate target greedy decision at the same logical row.
                    if outputs != decisions[:len(outputs)]:
                        failed.append(dict(kind='target_decision_mismatch', row=row))
                    if drafts[:n] != outputs[:n]:
                        failed.append(dict(kind='accepted_draft_mismatch', row=row))
                    if row['rejection_position'] is not None and n < len(drafts) and drafts[n] == decisions[n]:
                        failed.append(dict(kind='incorrect_rejection', row=row))
                    records.append(row)
                elif event['event'] == 'kv_logical_commit':
                    if row['committed_kv_length'] != row['prior_committed_kv_length'] + row['query_length'] - row['rejected_speculative_positions']:
                        failed.append(dict(kind='commit_accounting_mismatch', row=row))
                    if row['accepted_history_length'] != row['prior_accepted_history_length'] + row['num_output']:
                        failed.append(dict(kind='history_commit_mismatch', row=row))
                    commits.append(row)
    return dict(verification_calls=verification_calls, verification_rows=len(records), logical_commit_rows=len(commits),
        prefix_acceptance_counts={str(n): sum(r['accepted_drafts'] == n for r in records) for n in range(6)},
        proposed=sum(len(r['proposed_ids']) for r in records),
        accepted_drafts=sum(r['accepted_drafts'] for r in records),
        failures=failed, records=records,
        scope='Direct target decision and logical commit accounting; physical KV bytes and equivalence of numerical execution are separate gates')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--traces', type=Path)
    parser.add_argument('--output', type=Path, help='New output file; existing files are never overwritten')
    parser.add_argument('--require-diverse', action='store_true')
    args = parser.parse_args()
    report = trace_summary(args.traces) if args.traces else short_summary()
    if args.require_diverse:
        real = [(len(r['proposed_ids']), r['accepted_drafts']) for r in report['records'] if r['proposed_ids']]
        report['diverse_coverage'] = dict(zero=any(a == 0 for n, a in real),
            partial=any(0 < a < n for n, a in real), full=any(a == n for n, a in real))
        if not all(report['diverse_coverage'].values()):
            report['failures'].append(dict(reason='Missing real zero/partial/full acceptance coverage'))
    print(json.dumps({k: v for k, v in report.items() if k != 'records'}, indent=2))
    out = ROOT / 'local-evidence'
    out.mkdir(exist_ok=True)
    target = args.output or out / ('trace-analysis.json' if args.traces else 'short-analysis.json')
    with target.open('x') as stream:
        json.dump(report, stream, indent=2)
    if report.get('failures'):
        raise SystemExit(1)
