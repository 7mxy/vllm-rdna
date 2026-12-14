"""Short serving check for one test server. Usage: client.py <base_url> <out.json>

1. tiny warm request (64-token prompt, 32 tokens)
2. c1: one ~8K-token prompt, 128 tokens, temperature 0 (TTFT -> prefill tok/s, decode tok/s, text)
3. c4: four different ~8K-token prompts at once, 128 tokens each (aggregate + per-request tok/s, texts)
Prompts are deterministic (fixed seeds), so texts can be compared across servers.
"""
import json
import random
import sys
import threading
import time
import urllib.request

BASE, OUT = sys.argv[1], sys.argv[2]
WORDS = ['ledger', 'harbor', 'signal', 'copper', 'meadow', 'vector', 'orbit', 'lantern', 'quartz', 'river', 'module', 'anchor',
         'prism', 'cinder', 'valley', 'thread']


def post(path, body, timeout=900):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    return urllib.request.urlopen(req, timeout=timeout)


def ntok(text):
    return json.load(post('/tokenize', {'model': 'dsv4-flash', 'prompt': text}, 60))['count']


def prompt(seed, target):
    rng = random.Random(seed)

    def make(n):
        body = ' '.join(rng.choice(WORDS) + ('.' if i % 13 == 12 else '') for i in range(n))
        return ('Below is a log of code words.\n\n' + body +
                '\n\nQuestion: which word appears most often in the log above, and what are the last five words? Answer briefly.\n')
    n = target
    text = make(n)
    rng = random.Random(seed)
    n = int(n * target / ntok(text))
    rng = random.Random(seed)
    text = make(n)
    return text, ntok(text)


def stream(text, max_tokens, result):
    body = {'model': 'dsv4-flash', 'prompt': text, 'max_tokens': max_tokens, 'temperature': 0, 'stream': True,
            'stream_options': {'include_usage': True}}
    start = time.time()
    first = last = None
    pieces, usage = [], None
    try:
        for line in post('/v1/completions', body):
            if not line.startswith(b'data: ') or b'[DONE]' in line:
                continue
            data = json.loads(line[6:])
            if data.get('usage'):
                usage = data['usage']
            for choice in data.get('choices') or []:
                if choice.get('text'):
                    now = time.time()
                    first = first or now
                    last = now
                    pieces.append(choice['text'])
    except Exception as exc:
        result['error'] = repr(exc)
    done = time.time()
    toks = (usage or {}).get('completion_tokens')
    result.update(start=start, ttft_s=None if first is None else round(first - start, 3), total_s=round(done - start, 3),
                  completion_tokens=toks, text=''.join(pieces),
                  decode_tok_s=None if not (toks and first and last and last > first) else round((toks - 1) / (last - first), 2))
    return result


def main():
    report = dict(base=BASE, t=time.time())
    try:
        report['warm'] = stream('The capital of France is', 32, {})
        p1, c1n = prompt(101, 8000)
        r = stream(p1, 128, dict(prompt_tokens=c1n))
        if r.get('ttft_s'):
            r['prefill_tok_s'] = round(c1n / r['ttft_s'], 1)
        report['c1'] = r
        prompts = [prompt(201 + i, 8000) for i in range(4)]
        results = [dict(prompt_tokens=n) for _, n in prompts]
        threads = [threading.Thread(target=stream, args=(p, 128, res)) for (p, _), res in zip(prompts, results)]
        t0 = time.time()
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        wall = time.time() - t0
        toks = sum(r.get('completion_tokens') or 0 for r in results)
        report['c4'] = dict(requests=results, wall_s=round(wall, 2), total_completion_tokens=toks,
                            prompt_tokens=sum(n for _, n in prompts),
                            agg_tok_s_incl_prefill=round(toks / wall, 2),
                            per_request_decode_tok_s=[r.get('decode_tok_s') for r in results],
                            max_ttft_s=max((r.get('ttft_s') or 0) for r in results))
    except Exception as exc:
        report['error'] = repr(exc)
    with open(OUT, 'w') as stream_out:
        json.dump(report, stream_out, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k in ('error',)}))


main()
