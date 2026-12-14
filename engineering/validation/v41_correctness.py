"""V4.1 step-0 correctness: fixed prompts at temperature 0, run twice (determinism), sanity answers, token ids saved.
Usage: v41_correctness.py <base> <out.json>"""
import json, sys, time, urllib.request
BASE, OUT = sys.argv[1], sys.argv[2]
CHAT = [('What is the capital of France? Answer in one word.', ['paris']),
        ('Compute 17 + 26. Reply with just the number.', ['43']),
        ('Write a Python function fib(n) that returns the n-th Fibonacci number recursively.', ['def fib']),
        ('Name the chemical symbol for gold.', ['au'])]
COMP = ['The capital of France is', 'def quicksort(arr):\n', 'In 1969, the first humans to walk on the Moon were']


def post(path, body):
    r = urllib.request.Request(BASE + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(r, timeout=1800))


res = {'chat': [], 'completions': []}
for rep in range(2):
    for q, want in CHAT:
        t = time.time()
        o = post('/v1/chat/completions', dict(model='dsv4-flash', messages=[dict(role='user', content=q)], max_tokens=600, temperature=0))
        m = o['choices'][0]['message']
        content = (m.get('content') or ''); reasoning = (m.get('reasoning_content') or m.get('reasoning') or '')
        ok = any(w in content.lower() for w in want)
        res['chat'].append(dict(rep=rep, q=q, ok=ok, content=content, reasoning=reasoning[:2000], usage=o.get('usage'), s=round(time.time() - t, 1)))
        print(json.dumps(dict(rep=rep, q=q[:40], ok=ok, content=content[:160], reasoning_head=reasoning[:120], s=round(time.time() - t, 1))), flush=True)
    for p in COMP:
        o = post('/v1/completions', dict(model='dsv4-flash', prompt=p, max_tokens=64, temperature=0, logprobs=1))
        c = o['choices'][0]
        res['completions'].append(dict(rep=rep, prompt=p, text=c['text'], logprobs=(c.get('logprobs') or {}).get('token_logprobs')))
        print(json.dumps(dict(rep=rep, prompt=p[:30], text=c['text'][:160])), flush=True)
n = len(CHAT)
det_chat = all(res['chat'][i]['content'] == res['chat'][i + n]['content'] and res['chat'][i]['reasoning'] == res['chat'][i + n]['reasoning'] for i in range(n))
m = len(COMP)
det_comp = all(res['completions'][i]['text'] == res['completions'][i + m]['text'] and res['completions'][i]['logprobs'] == res['completions'][i + m]['logprobs'] for i in range(m))
res['summary'] = dict(sanity_ok=sum(r['ok'] for r in res['chat'][:n]), of=n, deterministic_chat=det_chat, deterministic_completions_bitwise_logprobs=det_comp)
print('SUMMARY', json.dumps(res['summary']), flush=True)
json.dump(res, open(OUT, 'w'), indent=1)
