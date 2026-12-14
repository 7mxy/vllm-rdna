"""CPU-only, non-overwriting recovery of completed long1 evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

from analyze_campaign import first_difference

ROOT = Path(__file__).resolve().parent
EVIDENCE = Path('/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-recovery-20261027/fast-correct-dspark-20261104')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-name', default='recovered-long1.json')
    args = parser.parse_args()
    if Path(args.output_name).name != args.output_name:
        raise ValueError('Output must be a simple new filename')
    report = {'source': str(EVIDENCE), 'arms': {}, 'sha256': {}}
    for label in 'ABC':
        directory = EVIDENCE / ('long-' + label)
        single = json.loads((directory / ('qual-' + label + '-single.json')).read_text())
        attempts = single['attempts']
        timings = [r['ttft_seconds'] for r in attempts if r.get('ttft_seconds') is not None]
        arm = dict(single_attempts=len(attempts),
                   single_recovered=sum(bool(r.get('recovered')) for r in attempts),
                   single_exact=sum(bool(r.get('exact_match')) for r in attempts),
                   ttft_median_seconds=statistics.median(timings) if timings else None,
                   attempts=[{k: r.get(k) for k in ('repeat', 'key', 'recovered', 'exact_match',
                       'failure_type', 'ttft_seconds', 'wall_seconds', 'usage', 'prompt_sha256', 'token_ids')}
                       for r in attempts],
                   runner_verdict=json.loads((directory / 'verdict.json').read_text()))
        concurrent = directory / 'concurrency4.json'
        if concurrent.exists():
            data = json.loads(concurrent.read_text())
            arm['concurrency'] = dict(recovered=sum(bool(r.get('recovered')) for r in data['results']),
                total=len(data['results']), all_recovered=data['all_recovered'],
                wall_seconds=data['wall_seconds'], results=data['results'])
        arm['ppl_files'] = [str(p) for p in directory.glob('*ppl*')]
        report['arms'][label] = arm
    # Preserve provenance for every local result/log and the original source/binary
    # hash manifests; never mutate the sealed campaign or rewrite old evidence.
    paths = [EVIDENCE / 'state-long1.json']
    paths += list((EVIDENCE / 'boundary43-c2-handoff-long1').rglob('*'))
    for label in 'ABC':
        paths += list((EVIDENCE / ('long-' + label)).rglob('*'))
    for path in sorted(set(paths)):
        if path.is_file():
            with path.open('rb') as stream:
                report['sha256'][str(path)] = hashlib.file_digest(stream, 'sha256').hexdigest()
    report['matched_single_comparisons'] = {}
    for left, right in [('A', 'B'), ('B', 'C')]:
        pairs = []
        for a, b in zip(report['arms'][left]['attempts'], report['arms'][right]['attempts']):
            if (a['repeat'], a['key'], a['prompt_sha256']) != (b['repeat'], b['key'], b['prompt_sha256']):
                raise ValueError('Unmatched prompt identity')
            pairs.append(dict(repeat=a['repeat'], key=a['key'],
                              first_difference=first_difference(a['token_ids'], b['token_ids'])))
        report['matched_single_comparisons'][left + '-' + right] = pairs
    report['caveats'] = ['Gate process success is not retrieval success.',
        '64-token recovery criterion unchanged; all failures retained.',
        'Concurrency legacy harness did not capture token IDs.',
        'Logical bookkeeping does not establish physical KV equivalence.',
        'TTFT includes end-to-end request overhead, not pure prefill kernel time.']
    target = ROOT / 'local-evidence' / args.output_name
    with target.open('x') as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps({k: {key: value for key, value in arm.items()
                          if key not in ('attempts', 'concurrency')}
                      | {'concurrency_recovered': arm.get('concurrency', {}).get('recovered')}
                      for k, arm in report['arms'].items()}, indent=2))


if __name__ == '__main__':
    main()
