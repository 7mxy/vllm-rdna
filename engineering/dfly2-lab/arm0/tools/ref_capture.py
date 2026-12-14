"""Greedy reference capture / compare for rebase exactness gates.
capture: python ref_capture.py capture http://127.0.0.1:18321 OUT.json [--long]
compare: python ref_capture.py compare REF.json NEW.json   (exit 0 = bitwise identical text + token logprobs)
Fixed prompt set: 6 short prompts x 64 tokens; --long adds 4 prompts of ~8K/~12K tokens (needs MAXLEN>=16384)."""
import json, sys, urllib.request
SHORT = ['The capital of France is', 'def quicksort(arr):\n', 'In 1969, the first humans to walk on the Moon were',
         'Explain step by step why the sky is blue.', 'Translate to German: The weather is nice today.', '12 * 37 + 5 ='] 
def longp(n_items, seed):
    return ' '.join('record %d: value %d;' % (i, (i * 7919 + seed) % 9000 + 1000) for i in range(n_items)) + '\nThe value of record 17 is'
LONG = [longp(1100, 1), longp(1100, 2), longp(1650, 3), longp(1650, 4)]  # ~8K, ~8K, ~12K, ~12K tokens
def post(b, prompt):
    r = urllib.request.Request(b + '/v1/completions', json.dumps(dict(model='dsv4-flash', prompt=prompt, max_tokens=64, temperature=0, logprobs=1)).encode(), {'Content-Type': 'application/json'})
    o = json.load(urllib.request.urlopen(r, timeout=3600)); c = o['choices'][0]
    return dict(prompt_tokens=o['usage']['prompt_tokens'], text=c['text'], tokens=c['logprobs']['tokens'], lp=c['logprobs']['token_logprobs'])
if sys.argv[1] == 'capture':
    ps = SHORT + (LONG if '--long' in sys.argv else [])
    res = [dict(i=i, **post(sys.argv[2], p)) for i, p in enumerate(ps)]
    json.dump(res, open(sys.argv[3], 'w'), indent=1); print('captured', len(res), [r['prompt_tokens'] for r in res])
else:
    a, b = json.load(open(sys.argv[2])), json.load(open(sys.argv[3])); bad = 0
    for x, y in zip(a, b):
        ok = x['tokens'] == y['tokens'] and x['lp'] == y['lp']
        if not ok:
            bad += 1; d = next((k for k, (p, q) in enumerate(zip(x['tokens'], y['tokens'])) if p != q), None)
            print('MISMATCH prompt', x['i'], 'first token diff at', d, 'max|dlp|', max(abs(p - q) for p, q in zip(x['lp'], y['lp'])))
    n = min(len(a), len(b)); print('EXACT' if bad == 0 and len(a) == len(b) else 'FAIL', f'{n - bad}/{n}'); sys.exit(0 if bad == 0 and len(a) == len(b) else 1)
