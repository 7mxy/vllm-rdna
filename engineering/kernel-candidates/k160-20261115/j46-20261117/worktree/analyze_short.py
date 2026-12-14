"""Summarize completed short arms without treating text equality as correctness."""
import json
from pathlib import Path

ROOT = Path('/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-recovery-20261027/fast-correct-dspark-20261104')


def first_difference(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return dict(position=i, left=x, right=y)
    return None if len(a) == len(b) else dict(position=min(len(a), len(b)), lengths=[len(a), len(b)])


def main():
    arms = {}
    for label in 'ABC':
        path = ROOT / ('short-' + label) / 'short-summary.json'
        if path.exists():
            arms[label] = json.loads(path.read_text())
    result = dict(arms={k: dict(throughput=v['throughput'],
        c1_distinct_sequences=v['c1_distinct_sequences'], memory=v['sampled_peak_memory'])
        for k, v in arms.items()}, comparisons={})
    for left, right in [('A', 'B'), ('B', 'C')]:
        if left not in arms or right not in arms:
            continue
        differences = []
        for lgroup, rgroup in zip(arms[left]['results'], arms[right]['results']):
            assert lgroup['concurrency'] == rgroup['concurrency']
            for i, (lreq, rreq) in enumerate(zip(lgroup['requests'], rgroup['requests'])):
                assert lreq['prompt_sha256'] == rreq['prompt_sha256']
                difference = first_difference(lreq['token_ids'], rreq['token_ids'])
                if difference is not None:
                    differences.append(dict(repeat=lgroup['repeat'], concurrency=lgroup['concurrency'], request=i, **difference))
        result['comparisons'][left + '_to_' + right] = dict(
            gain_percent={str(c): (arms[right]['throughput'][str(c)]/arms[left]['throughput'][str(c)]-1)*100 for c in (1,4)},
            mismatched_sequences=len(differences), first_differences=differences)
    print(json.dumps(result, indent=2))
    (Path(__file__).parent / 'local-evidence/short-comparison.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
