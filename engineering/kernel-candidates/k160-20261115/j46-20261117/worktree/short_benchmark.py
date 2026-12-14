"""Matched short SSE benchmark; counts only emitted accepted output token IDs."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import threading
import time
import urllib.request

import psutil

CAMPAIGN = Path('/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-recovery-20261027')
sys.path.insert(0, str(CAMPAIGN))
from dspark_benchmark import parse_counters, metric_delta
from dspark_followup_benchmark import PROMPTS

BASE = os.environ.get('FAST_BASE', 'http://127.0.0.1:18321')
OUT = Path(os.environ['ARM_OUT'])


def post(path, body, timeout=150):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(),
                                 {'Content-Type': 'application/json'})
    return urllib.request.urlopen(req, timeout=timeout)


def request(ids, count=64, ignore_eos=True):
    body = dict(model='dsv4-flash', prompt=ids, max_tokens=count, temperature=0,
                ignore_eos=ignore_eos, stream=True, return_token_ids=True,
                stream_options={'include_usage': True})
    start = time.perf_counter_ns()
    first = None
    tokens, chunks, text = [], [], []
    usage = None
    with post('/v1/completions', body) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith('data:') or line[5:].strip() == '[DONE]':
                continue
            event = json.loads(line[5:].strip())
            if 'error' in event:
                raise RuntimeError(event)
            if event.get('usage'):
                usage = event['usage']
            for choice in event.get('choices', []):
                ids_out = choice.get('token_ids') or []
                if ids_out:
                    now = time.perf_counter_ns()
                    first = now if first is None else first
                    chunks.append(dict(time_ns=now, token_ids=ids_out))
                    tokens.extend(ids_out)
                text.append(choice.get('text', ''))
    end = time.perf_counter_ns()
    assert first is not None and usage is not None
    assert usage['prompt_tokens'] == len(ids)
    assert usage['completion_tokens'] == len(tokens)
    assert len(tokens) == count if ignore_eos else 0 < len(tokens) <= count
    return dict(prompt_tokens=len(ids), prompt_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                token_ids=tokens, text=''.join(text), usage=usage, chunks=chunks,
                start_ns=start, first_token_ns=first, end_ns=end,
                ttft_s=(first-start)/1e9, wall_s=(end-start)/1e9,
                accepted_output_tok_s=len(tokens)/((end-start)/1e9),
                decode_span_tok_s=(len(tokens)-len(chunks[0]['token_ids']))/max((end-first)/1e9, 1e-9))


def counters():
    with urllib.request.urlopen(BASE + '/metrics', timeout=10) as response:
        return parse_counters(response.read().decode())


def main():
    prompts = []
    for prompt in PROMPTS:
        with post('/tokenize', dict(model='dsv4-flash',
                  messages=[dict(role='user', content=prompt)], add_generation_prompt=True)) as response:
            prompts.append(json.load(response)['tokens'])
    (OUT / 'prompts.json').write_text(json.dumps(dict(prompts=PROMPTS, token_ids=prompts), indent=2))
    peaks = dict(host_rss=0, vram={})
    stop = threading.Event()
    parent = psutil.Process(os.getppid())
    def memory():
        while not stop.wait(.2):
            rss = 0
            for process in parent.children(recursive=True):
                try:
                    rss += process.memory_info().rss
                except psutil.Error:
                    pass
            peaks['host_rss'] = max(peaks['host_rss'], rss)
            for path in Path('/sys/class/drm').glob('card[0-9]*/device/mem_info_vram_used'):
                try:
                    peaks['vram'][str(path)] = max(peaks['vram'].get(str(path), 0), int(path.read_text()))
                except OSError:
                    pass
    thread = threading.Thread(target=memory, daemon=True)
    thread.start()
    results = []
    try:
        request(prompts[0], 8)
        for repeat in range(3):
            for concurrency in (1, 4):
                selected = prompts[:1] if concurrency == 1 else prompts
                before = counters()
                start = time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                    outputs = list(pool.map(request, selected))
                wall = time.perf_counter() - start
                time.sleep(.3)
                delta = metric_delta(before, counters(), int(os.environ['DS_WIDTH']), wall)
                row = dict(repeat=repeat, concurrency=concurrency, wall_s=wall,
                           accepted_output_tokens=sum(len(r['token_ids']) for r in outputs),
                           accepted_output_tok_s=sum(len(r['token_ids']) for r in outputs)/wall,
                           draft_metrics=delta, requests=outputs)
                results.append(row)
                with (OUT / 'short-results.jsonl').open('a') as stream:
                    stream.write(json.dumps(row) + '\n')
                print('SHORT', os.environ['FAST_ARM'], repeat, concurrency, row['accepted_output_tok_s'], flush=True)
        # Real engine maximum-output boundary and ordinary EOS handling probes.
        boundaries = [request(prompts[0], n) for n in (1, 2, 7)]
        with post('/tokenize', dict(model='dsv4-flash', messages=[dict(role='user', content='Reply with only the word OK.')], add_generation_prompt=True)) as response:
            eos_prompt = json.load(response)['tokens']
        eos_probe = request(eos_prompt, 32, ignore_eos=False)
    finally:
        stop.set()
        thread.join(timeout=2)
    summary = dict(arm=os.environ['FAST_ARM'], width=int(os.environ['DS_WIDTH']),
        throughput={str(c): statistics.median(r['accepted_output_tok_s'] for r in results if r['concurrency'] == c) for c in (1, 4)},
        c1_distinct_sequences=len({tuple(r['requests'][0]['token_ids']) for r in results if r['concurrency'] == 1}),
        results=results, boundaries=boundaries, eos_probe=eos_probe,
        sampled_peak_memory=peaks, memory_poll_interval_s=.2,
        scope='Short completion/throughput only. No retrieval, PPL or target-equivalence PASS implied.')
    (OUT / 'short-summary.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
