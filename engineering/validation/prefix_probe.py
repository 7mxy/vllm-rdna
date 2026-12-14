"""Matched cache-state numerical probe; refuses an unexpected cache setting."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import time

from sustained_measure import HTTP
from chat_measure import chat_tokens


def prefix_enabled(metrics):
    found = set()
    for name in metrics:
        if name.startswith('vllm:cache_config_info{'):
            match = re.search(r'enable_prefix_caching="(True|False)"', name)
            if match:
                found.add(match[1] == 'True')
    if len(found) != 1:
        raise RuntimeError('Cannot establish prefix-cache setting from live metrics')
    return found.pop()


def common_prefix(a, b):
    return next((i for i, values in enumerate(zip(a, b)) if values[0] != values[1]), min(len(a), len(b)))


def fingerprint(choice):
    if choice.get('token_ids') is None or not choice.get('logprobs'):
        raise RuntimeError('Missing token IDs/logprobs; cannot qualify numerical parity')
    return dict(token_ids=choice['token_ids'], logprobs=choice['logprobs'])


def comparison(reference, actual):
    return dict(token_ids_equal=reference['token_ids'] == actual['token_ids'],
                logprobs_equal=reference['logprobs'] == actual['logprobs'])


def assess_cases(cases, enabled, expected_ids):
    """Reject missing cases/repeats/comparisons rather than passing all([])."""
    if not expected_ids or len(cases) != len(expected_ids) or {c['case_id'] for c in cases} != set(expected_ids):
        raise RuntimeError('Incomplete/duplicate numerical case coverage')
    checks = []
    for case in cases:
        requests = case['requests']
        if [r['repeat'] for r in requests] != [1, 2]:
            raise RuntimeError('Missing numerical repeat coverage')
        required = [requests[1].get('same_boot_repeat')]
        if enabled:
            required += [r.get('versus_cache_off') for r in requests]
        for check in required:
            if not isinstance(check, dict) or set(check) != {'token_ids_equal', 'logprobs_equal'} or any(type(v) is not bool for v in check.values()):
                raise RuntimeError('Missing/invalid token-and-logprob comparison')
            checks.append(check)
    expected_count = len(expected_ids)*(3 if enabled else 1)
    if len(checks) != expected_count:
        raise RuntimeError('Incomplete numerical comparison count')
    return ('pass' if all(all(check.values()) for check in checks) else 'fail'), len(checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--base', default='http://127.0.0.1:18320')
    parser.add_argument('--expect-prefix', choices=('off', 'on'), required=True)
    parser.add_argument('--reference', type=Path)
    args = parser.parse_args()
    enabled = args.expect_prefix == 'on'
    if enabled and args.reference is None:
        parser.error('Cache-on candidate requires the matched cache-off reference result')
    initial = HTTP.ensure_idle(args.base)
    if prefix_enabled(initial) != enabled:
        raise RuntimeError('Unexpected live prefix-cache setting; no requests admitted')
    reference = None if args.reference is None else json.loads(args.reference.read_text())
    if reference is not None and (reference.get('state') != 'complete' or reference['prefix_enabled']):
        raise RuntimeError('Reference must be a completed cache-off control')
    rng = random.Random(20261129)
    vocab = ['ledger', 'harbor', 'signal', 'copper', 'meadow', 'vector', 'orbit', 'lantern', 'quartz', 'river']
    cases = []
    for size in (2000, 8000):
        words = [rng.choice(vocab) for _ in range(size)]
        prefix = 'Reference list for prefix probe 20261129:\n'+' '.join(words)
        for suffix in ('Report the first and last words of the reference list.',
                       'Report the first two words of the reference list.'):
            ids = chat_tokens(args.base, prefix+'\n'+suffix)
            cases.append(dict(case_id=f'words{size}-suffix{len(cases)%2}', prompt_ids=ids))
    if reference is not None:
        reference_gate, _ = assess_cases(reference['cases'], False, [c['case_id'] for c in cases])
        if reference_gate != 'pass' or reference.get('numerical_smoke_gate') != 'pass':
            raise RuntimeError('Uncached control did not pass its complete numerical smoke gate')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out/'logs').mkdir()
    report = dict(state='running', prefix_enabled=enabled,
        started_utc=datetime.now(timezone.utc).isoformat(), cases=[], production_changed=False,
        protocol='Non-thinking templated chat; serial first-visit/repeat pairs at two prefix sizes and two shared-prefix suffixes; max32 greedy tokens, IDs+logprobs20.',
        limitations=['Only serial short-output smoke/numerical cases; not eviction, c2/c4, context capacity or stability qualification.',
                     'First visit is not guaranteed globally cold; cache metrics must establish actual reuse.',
                     'Synchronous latency includes generation; this is not a streaming TTFT speed receipt.',
                     'Token/logprob parity is checked, not intermediate tensor equivalence.'])
    def save():
        tmp = out/'result.tmp'
        tmp.write_text(json.dumps(report, indent=2)+'\n')
        tmp.replace(out/'result.json')
    (out/'manifest.json').write_text(json.dumps(dict(phase='P1', run_id=out.name,
        hypothesis='Repeated-prefix cache reuse preserves generated tokens and logprobs against matched uncached control.',
        expected_prefix_enabled=enabled, reference=None if args.reference is None else str(args.reference),
        workload_seed=20261129, max_requests=8, max_output_tokens=256,
        per_request_timeout_seconds=240, production_changed=False,
        request_ids=[dict(case_id=c['case_id'], prompt_sha256=hashlib.sha256(json.dumps(c['prompt_ids']).encode()).hexdigest(),
                         prompt_tokens=len(c['prompt_ids'])) for c in cases],
        common_prefix_lengths=[common_prefix(cases[i]['prompt_ids'], cases[i+1]['prompt_ids']) for i in (0, 2)]), indent=2)+'\n')
    (out/'rollback.md').write_text('''# Prefix-probe rollback

This HTTP client does not enable/disable caching or alter runtime assets. Stop only
its owned process to prevent new submissions; verify admitted requests drain and
health remains200. Preserve partial results. Do not reset caches or restart the
production server as client cleanup. Any cache-on candidate must already be in a
separately authorized guarded window with its own verified restore procedure.
The cache-off probe is safe to abandon without a service change. No promotion is
authorized by a passed probe; concurrency/eviction/long-output/stability gates remain.
''')
    save()
    try:
        for case in cases:
            item = dict(case_id=case['case_id'], requests=[])
            report['cases'].append(item)
            matched = None if reference is None else next(
                c for c in reference['cases'] if c['case_id'] == case['case_id'])
            for repeat in (1, 2):
                before = HTTP.ensure_idle(args.base)
                if prefix_enabled(before) != enabled:
                    raise RuntimeError('Live cache configuration changed')
                body = dict(model='dsv4-flash', prompt=case['prompt_ids'], max_tokens=32,
                            temperature=0, seed=20261129, ignore_eos=False,
                            return_token_ids=True, logprobs=20)
                start = time.monotonic()
                response = json.loads(HTTP.fetch(args.base, '/v1/completions', body, timeout=240))
                elapsed = time.monotonic()-start
                after = HTTP.metrics(args.base)
                generated = response['usage']['completion_tokens']
                observed = HTTP.total(after, 'generation_tokens_total')-HTTP.total(before, 'generation_tokens_total')
                values = fingerprint(response['choices'][0])
                request = dict(repeat=repeat, seconds=elapsed, usage=response['usage'],
                    prompt_sha256=hashlib.sha256(json.dumps(case['prompt_ids']).encode()).hexdigest(),
                    values=values, finish_reason=response['choices'][0]['finish_reason'],
                    cache_queries=HTTP.total(after, 'prefix_cache_queries_total')-HTTP.total(before, 'prefix_cache_queries_total'),
                    cache_hits=HTTP.total(after, 'prefix_cache_hits_total')-HTTP.total(before, 'prefix_cache_hits_total'),
                    observed_generation_tokens=observed)
                if repeat == 2:
                    request['same_boot_repeat'] = comparison(item['requests'][0]['values'], values)
                if matched:
                    control = matched['requests'][repeat-1]
                    if control['prompt_sha256'] != request['prompt_sha256']:
                        raise RuntimeError('Reference workload fingerprint mismatch')
                    request['versus_cache_off'] = comparison(control['values'], values)
                item['requests'].append(request)
                save()
                print(f"{case['case_id']} rep{repeat}: {elapsed:.2f}s, hits={request['cache_hits']}, "
                      f"repeat={request.get('same_boot_repeat')}, control={request.get('versus_cache_off')}", flush=True)
                if observed != generated:
                    raise RuntimeError('Additional generation detected; stop admission')
        report['numerical_smoke_gate'], report['numerical_comparison_count'] = assess_cases(
            report['cases'], enabled, [c['case_id'] for c in cases])
        report['reuse_observed'] = any(r['cache_hits'] > 0 for c in report['cases'] for r in c['requests'])
        report['qualification_smoke_gate'] = 'pass' if report['numerical_smoke_gate'] == 'pass' and (not enabled or report['reuse_observed']) else 'fail'
        report['state'] = 'complete'
    except BaseException as error:
        report.update(state='failed', error=repr(error))
        raise
    finally:
        report['finished_utc'] = datetime.now(timezone.utc).isoformat()
        save()
        (out/'handoff.json').write_text(json.dumps(dict(status=report['state'], active_run=None,
            objective_complete=False, production_changed=False,
            next_action='Inspect all numerical checks and cache reuse; a complete run is not a passed full-model gate. Cache-on qualification requires its authorized isolated window.'), indent=2)+'\n')
    if report.get('qualification_smoke_gate') != 'pass':
        raise SystemExit(6)


if __name__ == '__main__':
    main()
