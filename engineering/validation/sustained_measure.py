"""Bounded continuous-refill HTTP diagnostic. No runtime settings are changed."""
import argparse
import ast
import hashlib
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import threading
import time

ROOT = Path('/opt/deepseek-v41/rebase-evidence')
SPEC = importlib.util.spec_from_file_location('live_measurement', ROOT/'decode-balance-ab-20261129/live_performance.py')
HTTP = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(HTTP)


def refill(items, concurrency, run, can_admit=lambda: True,
           on_complete=lambda record: None):
    """Keep slots filled until inputs drain; return records in input order.

    On admission refusal, stop submitting new requests, drain this function's
    owned in-flight clients, and raise. No production process is signaled.
    """
    iterator = iter(enumerate(items))
    records = {}
    refused = False
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        pending = {}
        barrier = threading.Barrier(min(concurrency, len(items)))
        for _ in range(min(concurrency, len(items))):
            index, value = next(iterator)
            future = pool.submit(run, index, value, barrier)
            pending[future] = index
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                index = pending.pop(future)
                records[index] = future.result()
                on_complete(records[index])
            for _ in done:
                if refused:
                    break
                item = next(iterator, None)
                if item is None:
                    break
                if not can_admit():
                    refused = True
                    break
                index, value = item
                pending[pool.submit(run, index, value, None)] = index
    if refused:
        raise RuntimeError('Admission stopped; owned requests drained')
    return [records[i] for i in range(len(items))]


def describe(records):
    start = min(r['start_monotonic'] for r in records)
    first = min(r['first_chunk_monotonic'] for r in records)
    last = max(r['finish_monotonic'] for r in records)
    duration = last-start
    events = []
    for record in records:
        events += [(record['first_chunk_monotonic'], 1), (record['finish_monotonic'], -1)]
    events.sort()
    live = peak = 0
    for _, delta in events:
        live += delta
        peak = max(peak, live)
    return dict(tokens=sum(r['completion_tokens'] for r in records),
                seconds=duration,
                aggregate_tokens_per_second=sum(r['completion_tokens'] for r in records)/duration,
                mean_ttft_seconds=sum(r['ttft_seconds'] for r in records)/len(records),
                max_content_chunk_gap_seconds=max(r['max_content_chunk_gap_seconds'] for r in records),
                peak_overlapping_response_intervals=peak,
                overlap_caveat='Response lifetime overlap is not proof of simultaneous GPU execution.',
                first_content_offset_seconds=first-start,
                last_submit_offset_seconds=max(r['start_monotonic'] for r in records)-start,
                drain_tail_seconds=last-max(r['start_monotonic'] for r in records),
                requests=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--repeats', type=int, choices=(1, 2, 3), default=3)
    parser.add_argument('--tokens', type=int, default=400)
    args = parser.parse_args()
    if not 32 <= args.tokens <= 512:
        parser.error('Output limit must be 32-512 tokens')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out/'logs').mkdir()
    (out/'manifest.json').write_text(json.dumps(dict(phase='P0', run_id=out.name,
        hypothesis='Continuous refill and bounded chunk timelines distinguish batch tails from runtime stalls.',
        control_checkpoint='P0-control-seal-20261129T1051',
        changed_lever='Client arrival schedule; fixed request seed; no runtime setting changes.',
        request_count=args.repeats*3*8, output_tokens_per_request=args.tokens,
        soft_admission_budget_seconds=1500, per_request_timeout_seconds=240,
        production_changed=False, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        http_helper_sha256=hashlib.sha256(Path(HTTP.__file__).read_bytes()).hexdigest()), indent=2)+'\n')
    (out/'rollback.md').write_text('''# P0 HTTP diagnostic rollback

No production configuration, hooks, kernels or weights are changed. The only
changes are isolated measurement artifacts and diagnostic additions to the HTTP
helper. Its pre-change snapshot and SHA-256 are in P0-control-seal-20261129T1051.

Stop only this run's owned benchmark client to prevent further submissions; do
not kill/restart the production service. Confirm the admitted requests drain via
request counters and `/health` is 200 before another benchmark. Disconnecting a
client does not prove server cancellation. Preserve partial result.json and logs.

To revert the measurement helper, first confirm no later edit or active client
depends on it, then restore only that helper from the control checkpoint. This
does not change already-running Python interpreters and requires no service restart.
Never use old V4 rollback drop-ins as cleanup for this HTTP-only diagnostic.
''')
    base = 'http://127.0.0.1:18320'
    prompts_ast = ast.parse((ROOT/'moe-bench/multi_decode.py').read_text())
    prompts = next(ast.literal_eval(n.value) for n in prompts_ast.body if isinstance(n, ast.Assign)
                   and getattr(n.targets[0], 'id', '') == 'P')[:8]
    report = dict(state='running', started_utc=datetime.now(timezone.utc).isoformat(),
                  mode='continuous_refill', tokens_per_request=args.tokens,
                  fixed_seed=20261129, stages=[], production_changed=False,
                  caveats=['No cache reset; preceding stages affect LFU residency.',
                           'First content-chunk timing is not individual-token timing.',
                           'Continuous refill still has a finite-workload drain tail.',
                           'Counters do not prove exclusive hardware/system use.'])
    def save():
        tmp = out/'result.tmp'
        tmp.write_text(json.dumps(report, indent=2)+'\n')
        tmp.replace(out/'result.json')
    initial = HTTP.ensure_idle(base)
    report['metrics_before'] = initial
    save()
    HTTP.stream_one(base, 'The first three primes are', 16, diagnostic=True)
    started = time.monotonic()
    try:
        schedules = ((1, 2, 4), (4, 2, 1), (2, 1, 4))
        for rep in range(args.repeats):
            for concurrency in schedules[rep]:
                before = HTTP.ensure_idle(base)
                stage_start = datetime.now(timezone.utc).isoformat()
                stage = dict(repeat=rep+1, concurrency=concurrency,
                             started_utc=stage_start, state='running', requests=[])
                report['stages'].append(stage)
                save()
                def admit():
                    if time.monotonic()-started > 1500:
                        return False
                    now = HTTP.metrics(base)
                    active = HTTP.total(now, 'num_requests_running')+HTTP.total(now, 'num_requests_waiting')
                    return active <= concurrency
                def one(index, prompt, barrier):
                    record = HTTP.stream_one(base, prompt, args.tokens, barrier, diagnostic=True)
                    record['prompt_index'] = index
                    return record
                def progress(record):
                    stage['requests'].append(record)
                    save()
                requests = refill(prompts, concurrency, one, admit, progress)
                after = HTTP.metrics(base)
                stage.update(describe(requests))
                stage.update(repeat=rep+1, concurrency=concurrency, started_utc=stage_start,
                             finished_utc=datetime.now(timezone.utc).isoformat(), state='complete')
                observed = HTTP.total(after, 'generation_tokens_total')-HTTP.total(before, 'generation_tokens_total')
                stage['observed_generation_tokens'] = observed
                stage['other_generation_detected'] = observed != stage['tokens']
                stage['drafted_tokens'] = HTTP.total(after, 'spec_decode_num_draft_tokens_total')-HTTP.total(before, 'spec_decode_num_draft_tokens_total')
                stage['accepted_tokens'] = HTTP.total(after, 'spec_decode_num_accepted_tokens_total')-HTTP.total(before, 'spec_decode_num_accepted_tokens_total')
                save()
                print(f"rep{rep+1} c{concurrency}: {stage['aggregate_tokens_per_second']:.2f} tok/s; "
                      f"TTFT {stage['mean_ttft_seconds']:.3f}s; max chunk gap {stage['max_content_chunk_gap_seconds']:.3f}s; "
                      f"overlap {stage['peak_overlapping_response_intervals']}", flush=True)
                if stage['other_generation_detected']:
                    raise RuntimeError('Additional generation observed; no further admission')
        report['state'] = 'complete'
        report['metrics_after'] = HTTP.metrics(base)
        report['finished_utc'] = datetime.now(timezone.utc).isoformat()
    except BaseException as error:
        report['state'] = 'failed'
        report['error'] = repr(error)
        if report['stages'] and report['stages'][-1]['state'] == 'running':
            report['stages'][-1]['state'] = 'failed'
        raise
    finally:
        save()
        (out/'handoff.json').write_text(json.dumps(dict(phase='P0', active_run=None,
            objective_complete=False, status=report['state'], production_changed=False,
            next_action='Analyze chunk-gap timelines, variability, acceptance and repeat hashes before proposing a runtime change.'), indent=2)+'\n')


if __name__ == '__main__':
    main()
