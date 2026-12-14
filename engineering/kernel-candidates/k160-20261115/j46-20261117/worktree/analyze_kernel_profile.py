"""CPU-only analysis of sealed diagnostic spans, with explicit coverage gaps."""
import collections
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
ARM = Path('/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-recovery-20261027/fast-correct-dspark-20261104/kernelprofile2-C')


def stats(values):
    values = sorted(values)
    return dict(n=len(values), median=statistics.median(values),
                p95=values[max(0, math.ceil(.95 * len(values)) - 1)], worst=values[-1]) if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', type=Path, default=ARM)
    parser.add_argument('--output', type=Path, default=HERE / 'local-evidence/kernelprofile2-analysis.json')
    parser.add_argument('--compact', action='store_true')
    args = parser.parse_args()
    arm = args.arm
    by_sequence, sources = collections.defaultdict(dict), {}
    for path in sorted((arm / 'profile').glob('cycles-*.jsonl')):
        sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        for line in path.read_text().splitlines():
            row = json.loads(line)
            by_sequence[row['sequence']][row['rank']] = row
    events = []
    for path in sorted((arm / 'traces').glob('verification-*.jsonl')):
        sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        events += [json.loads(line) for line in path.read_text().splitlines()]
    cycles, gaps = [], []
    for seq, ranks in sorted(by_sequence.items()):
        if set(ranks) != {0, 1, 2, 3}:
            gaps.append(dict(sequence=seq, missing_ranks=sorted({0, 1, 2, 3} - set(ranks))))
            continue
        base = ranks[0]
        for rank, row in ranks.items():
            assert (row['scheduled'], row['workload'], row['num_tokens']) == (
                base['scheduled'], base['workload'], base['num_tokens']), (seq, rank)
        per_rank = {}
        for rank, row in ranks.items():
            totals, counts = collections.defaultdict(float), collections.Counter()
            for span in row['spans']:
                totals[span['name'] + ':event_ms'] += span['event_ms']
                totals[span['name'] + ':host_ms'] += span['host_ms']
                counts[span['name']] += 1
            totals['cycle_wall_ms'] = (row['finished_ns'] - row['started_ns']) / 1e6
            per_rank[rank] = dict(totals=totals, counts=counts)
        matching = [e for e in events if e['event'] == 'target_verification'
                    and base['started_ns'] <= e['time_ns'] <= base['finished_ns']]
        records = [r for e in matching for r in e['records']]
        metrics = {name: max(r['totals'].get(name, 0.) for r in per_rank.values())
                   for name in set().union(*(r['totals'].keys() for r in per_rank.values()))}
        metrics.update(target_execute_calls=per_rank[0]['counts']['target:execute'],
                       proposed=base['num_draft_tokens'], actual_batch_requests=base['num_reqs'])
        metrics.update({name + ':calls': count for name, count in per_rank[0]['counts'].items()})
        if matching:
            metrics.update(accepted_drafts=sum(r['accepted_drafts'] for r in records),
                rejected=sum(len(r['proposed_ids']) - r['accepted_drafts'] for r in records),
                emitted=sum(r['num_output'] for r in records),
                emitted_per_request=sum(r['num_output'] for r in records) / len(records))
        cycles.append(dict(sequence=seq, workload=base['workload'], has_prefill=base['has_prefill'],
            num_tokens=base['num_tokens'], padded_tokens=base['padded_tokens'],
            query_lengths=base['query_lengths'], metrics=metrics,
            trace_events=len(matching), per_rank=per_rank))
    grouped = collections.defaultdict(list)
    for cycle in cycles:
        key = 'ctx%d-c%d' % (cycle['workload']['context'], cycle['workload']['concurrency'])
        grouped[key].append(cycle)
    summaries = {}
    for key, rows in grouped.items():
        decode = [r for r in rows if not r['has_prefill']]
        names = sorted(set().union(*(r['metrics'].keys() for r in decode)))
        summaries[key] = dict(captured=len(rows), pure_decode=len(decode),
            trace_covered=sum(r['trace_events'] == 1 for r in decode),
            metrics={name: stats([r['metrics'][name] for r in decode if name in r['metrics']]) for name in names},
            worst_cycles=sorted([dict(sequence=r['sequence'], ms=r['metrics']['cycle_wall_ms'],
                actual_requests=r['metrics']['actual_batch_requests']) for r in decode],
                key=lambda r: r['ms'], reverse=True)[:3],
            batch_geometry=sorted(set((r['num_tokens'], r['padded_tokens'], tuple(r['query_lengths'])) for r in decode)))
    report = dict(arm=str(arm), sources_sha256=sources, summaries=summaries, gaps=gaps,
        cycles=cycles, caveats=[
            'All timing statistics are instrumented diagnostic spans, NOT production throughput.',
            'Metrics are per-cycle maximum worker spans; maxima of different categories can be on different ranks.',
            'Nested/overlapping categories must not be summed or called exclusive kernel times.',
            'Host dispatch and stream idle are included in event times; occupancy and kernel memory behavior unmeasured.',
            'Missing attention spans under graph replay are a coverage gap, NOT zero attention cost.',
            'Width5 was not captured in this arm; historical synchronized width matrix is not matched to these profiles.',
            'KV logical-commit timing does not establish physical KV equivalence.',
            'Scheduler CPU time is not directly instrumented; prepare_inputs is only worker preparation.'])
    target = args.output
    with target.open('x') as stream:
        json.dump(report, stream, indent=2)
    if args.compact:
        chosen = ('cycle_wall_ms', 'target:execute:event_ms', 'draft:propose:event_ms',
            'target:hip_sparse_decode:event_ms', 'target:rdna_forward_mqa:event_ms',
            'target:rdna__o_proj:event_ms', 'target:indexer:event_ms',
            'target:collective_all_reduce:event_ms', 'draft:collective_all_reduce:event_ms',
            'emitted_per_request', 'actual_batch_requests')
        print(json.dumps({k: dict(captured=s['captured'], geometry=s['batch_geometry'],
            metrics={m: s['metrics'][m] for m in chosen if m in s['metrics']})
            for k, s in summaries.items()}, indent=2))
    else:
        print(json.dumps(dict(summaries=summaries, gaps=gaps), indent=2))


if __name__ == '__main__':
    main()
