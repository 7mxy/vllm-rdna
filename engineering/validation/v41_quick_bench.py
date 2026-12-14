"""Quick V4.1 bench for slow arms: bitwise determinism (3 prompts x2, 24 tok, logprobs), c1 decode tok/s (128 tok),
2K-token prefill TTFT, c4 aggregate decode (4 x 64 tok). Writes JSON. Usage: v41_quick_bench.py <base> <out.json>"""
import json, sys, time, threading, urllib.request, random
B, OUT = sys.argv[1], sys.argv[2]
def post(path, b, timeout=1800):
    r = urllib.request.Request(B + path, json.dumps(b).encode(), {'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(r, timeout=timeout))
res = {}
P = ['The capital of France is', 'def quicksort(arr):\n', 'In 1969, the first humans to walk on the Moon were']
runs = []
for rep in range(2):
    for p in P:
        c = post('/v1/completions', dict(model='dsv4-flash', prompt=p, max_tokens=24, temperature=0, logprobs=1))['choices'][0]
        runs.append(dict(rep=rep, p=p, text=c['text'], lp=c['logprobs']['token_logprobs']))
res['det_runs'] = runs
res['deterministic_bitwise'] = all(runs[i]['text'] == runs[i + 3]['text'] and runs[i]['lp'] == runs[i + 3]['lp'] for i in range(3))
print('DETERMINISM bitwise:', res['deterministic_bitwise'], flush=True)
if not res['deterministic_bitwise']:
    json.dump(res, open(OUT, 'w'), indent=1)
    raise SystemExit('Determinism gate failed; stopping before performance tests')
t = time.time()
o = post('/v1/chat/completions', dict(model='dsv4-flash', messages=[dict(role='user', content='Explain how a B-tree differs from an LSM tree for write-heavy workloads.')], max_tokens=128, temperature=0, min_tokens=128))
dt = time.time() - t; u = o['usage']
res['c1'] = dict(completion_tokens=u['completion_tokens'], prompt_tokens=u['prompt_tokens'], seconds=round(dt, 2), tok_s=round(u['completion_tokens'] / dt, 2))
print('C1', json.dumps(res['c1']), flush=True)
random.seed(11); words = ['ledger', 'harbor', 'signal', 'copper', 'meadow', 'vector', 'orbit', 'lantern', 'quartz', 'river']
text = ' '.join(random.choice(words) for _ in range(2000))
t = time.time(); o = post('/v1/completions', dict(model='dsv4-flash', prompt=text, max_tokens=1, temperature=0)); dt = time.time() - t
res['prefill'] = dict(prompt_tokens=o['usage']['prompt_tokens'], seconds=round(dt, 2), tok_s=round(o['usage']['prompt_tokens'] / dt, 1))
print('PREFILL', json.dumps(res['prefill']), flush=True)
import os as _os
if _os.environ.get('PREFILL_LONG'):
    nlong = int(_os.environ['PREFILL_LONG'])
    words = ' '.join('item %d: %d' % (i, (i * 7919) % 900 + 100) for i in range(nlong // 10))
    t = time.time(); o = post('/v1/completions', dict(model='dsv4-flash', prompt=words + '\nSummary:', max_tokens=1, temperature=0)); dt = time.time() - t
    res['prefill_long'] = dict(prompt_tokens=o['usage']['prompt_tokens'], seconds=round(dt, 2), tok_s=round(o['usage']['prompt_tokens'] / dt, 1))
    print('PREFILL_LONG', json.dumps(res['prefill_long']), flush=True)
if _os.environ.get('PREFILL_FILES'):
    res['prefill_real'] = []
    for fp in _os.environ['PREFILL_FILES'].split(','):
        txt = open(fp, encoding='utf-8', errors='replace').read()[:int(_os.environ.get('PREFILL_FILE_CHARS', '40000'))]
        t = time.time(); o = post('/v1/completions', dict(model='dsv4-flash', prompt=txt, max_tokens=1, temperature=0)); dt = time.time() - t
        r_ = dict(file=_os.path.basename(fp), prompt_tokens=o['usage']['prompt_tokens'], seconds=round(dt, 2), tok_s=round(o['usage']['prompt_tokens'] / dt, 1))
        res['prefill_real'].append(r_); print('PREFILL_REAL', json.dumps(r_), flush=True)
if _os.environ.get('DECODE_DEPTH'):
    nd = int(_os.environ['DECODE_DEPTH'])
    words = ' '.join('note %d: %d' % (i, (i * 104729) % 900 + 100) for i in range(int(nd / 6.3)))
    p = words + '\nWrite a long story about the notes above.'
    t = time.time(); o1 = post('/v1/completions', dict(model='dsv4-flash', prompt=p, max_tokens=1, temperature=0)); t1 = time.time() - t
    t = time.time(); o2 = post('/v1/completions', dict(model='dsv4-flash', prompt=p, max_tokens=129, temperature=0, ignore_eos=True)); t2 = time.time() - t
    ng = o2['usage']['completion_tokens'] - 1
    res['decode_depth'] = dict(prompt_tokens=o1['usage']['prompt_tokens'], prefill_s=round(t1, 1), gen_tokens=ng, decode_tok_s=round(ng / max(t2 - t1, 1e-3), 2))
    print('DECODE_DEPTH', json.dumps(res['decode_depth']), flush=True)
outs = [None] * 4
def one(i):
    outs[i] = post('/v1/chat/completions', dict(model='dsv4-flash', messages=[dict(role='user', content='Write a short story about a lighthouse keeper, part %d.' % i)], max_tokens=64, min_tokens=64, temperature=0))['usage']['completion_tokens']
t = time.time(); th = [threading.Thread(target=one, args=(i,)) for i in range(4)]; [x.start() for x in th]; [x.join() for x in th]; dt = time.time() - t
res['c4'] = dict(tokens=sum(outs), seconds=round(dt, 2), agg_tok_s=round(sum(outs) / dt, 2))
print('C4', json.dumps(res['c4']), flush=True)
# c2 (added 2026-11-21): 2 x 128 tokens
outs2 = [None] * 2
def two(i):
    outs2[i] = post('/v1/chat/completions', dict(model='dsv4-flash', messages=[dict(role='user', content='Explain, step by step, how TCP congestion control works, part %d.' % i)], max_tokens=128, min_tokens=128, temperature=0))['usage']['completion_tokens']
t = time.time(); th = [threading.Thread(target=two, args=(i,)) for i in range(2)]; [x.start() for x in th]; [x.join() for x in th]; dt = time.time() - t
res['c2'] = dict(tokens=sum(outs2), seconds=round(dt, 2), agg_tok_s=round(sum(outs2) / dt, 2), per_stream_tok_s=round(sum(outs2) / dt / 2, 2))
print('C2', json.dumps(res['c2']), flush=True)
json.dump(res, open(OUT, 'w'), indent=1)
