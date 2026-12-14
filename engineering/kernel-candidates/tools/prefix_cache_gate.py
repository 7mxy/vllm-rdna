"""Prefix-cache check for long multi-turn sessions. Usage: prefix_cache_gate.py [base_url] [out.json] [prompt_tokens]
(defaults: $PROBE_BASE or http://127.0.0.1:18321, $ARM_OUT/kp-prefix-cache.json, 60000).
Session: turn 1 = long document + question; turn 2 = turn 1 + the model's answer + a follow-up question; turn 3 = a second
follow-up. Each turn is sent (a) normally and, for turns 2 and 3, also (b) with a unique cache_salt, which forces a full
prefill, so the cached and uncached answers can be compared token by token. Reports TTFT per request."""
import glob, json, os, sys, time, urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else os.environ.get('PROBE_BASE', 'http://127.0.0.1:18321')
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.environ.get('ARM_OUT', '.'), 'kp-prefix-cache.json')
TARGET = int(sys.argv[3]) if len(sys.argv) > 3 else int(os.environ.get('KP_PREFIX_TOKENS', '60000'))
MODEL = 'dsv4-flash'
CORPUS = '/opt/deepseek-v41/archive/framework-src/vllm-rdna-v031/vllm/**/*.py'


def post(path, body, timeout=1800):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    return urllib.request.urlopen(req, timeout=timeout)


def tokenize(text):
    return json.load(post('/tokenize', {'model': MODEL, 'prompt': text}, 120))['tokens']


def detok(ids):
    return json.load(post('/detokenize', {'model': MODEL, 'tokens': ids}, 120))['prompt']


def complete(ids, salt=None, max_tokens=48):
    body = {'model': MODEL, 'prompt': ids, 'max_tokens': max_tokens, 'temperature': 0, 'stream': True,
            'stream_options': {'include_usage': True}, 'return_token_ids': True}
    if salt:
        body['cache_salt'] = salt
    start = time.perf_counter(); ttft = None; text = ''; out_ids = []; usage = None
    for raw in post('/v1/completions', body):
        line = raw.decode('utf-8', 'replace').strip()
        if not line.startswith('data:') or line.endswith('[DONE]'):
            continue
        obj = json.loads(line[5:])
        usage = obj.get('usage') or usage
        for ch in obj.get('choices') or []:
            if ch.get('text') or ch.get('token_ids'):
                ttft = ttft or time.perf_counter() - start
            text += ch.get('text') or ''
            out_ids += ch.get('token_ids') or []
    wall = time.perf_counter() - start
    details = (usage or {}).get('prompt_tokens_details') or {}
    return dict(prompt_tokens=(usage or {}).get('prompt_tokens'), cached_tokens=details.get('cached_tokens'),
                ttft_s=round(ttft, 2) if ttft else None, wall_s=round(wall, 2), text=text, token_ids=out_ids)


def main():
    buf = []
    for name in sorted(glob.glob(CORPUS, recursive=True)):
        buf.append(open(name, encoding='utf-8', errors='replace').read())
        if sum(map(len, buf)) > TARGET * 4.3:
            break
    doc = tokenize(''.join(buf))[:TARGET]
    q = [tokenize('\n\nQuestion %d: %s\nAnswer:' % (i + 1, t)) for i, t in enumerate(
        ('In one sentence, what does the code above mainly implement?', 'Name one function or class defined above.',
         'Which Python package does the code above import most often?'))]
    rows, prompt = [], doc + q[0]
    first = complete(prompt)
    rows.append(dict(turn=1, mode='cold', **first))
    for turn in (2, 3):
        answer = rows[-1 if turn == 2 else -2]['token_ids'] or tokenize(rows[-1]['text'])
        prompt = prompt + answer + q[turn - 1]
        cached = complete(prompt)
        rows.append(dict(turn=turn, mode='cached', **cached))
        fresh = complete(prompt, salt='nocache-%d-%d' % (turn, int(time.time())))
        rows.append(dict(turn=turn, mode='salted_full_prefill', **fresh))
        same = cached['text'] == fresh['text'] and (not cached['token_ids'] or cached['token_ids'] == fresh['token_ids'])
        rows[-2]['equal_to_full_prefill'] = same
    repeat = complete(prompt)
    rows.append(dict(turn=3, mode='repeat_same_prompt', **repeat))
    ok = all(r.get('equal_to_full_prefill', True) for r in rows)
    json.dump(dict(base=BASE, target=TARGET, all_equal=ok, rows=rows), open(OUT, 'w'), indent=1)
    for r in rows:
        print('KP_PREFIX turn', r['turn'], r['mode'], 'pt', r['prompt_tokens'], 'cached', r['cached_tokens'], 'ttft', r['ttft_s'],
              'equal', r.get('equal_to_full_prefill'), repr(r['text'][:60]), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
