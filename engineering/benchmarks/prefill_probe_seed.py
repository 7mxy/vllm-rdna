"""Single-request prefill speed probe. Usage: prefill_probe.py <base_url> <target_prompt_tokens>"""
import json, sys, time, urllib.request, random
base, target = sys.argv[1], int(sys.argv[2])
import os; random.seed(int(os.environ.get("KP_PREFILL_SEED", "11")))
words = ['ledger','harbor','signal','copper','meadow','vector','orbit','lantern','quartz','river','module','anchor','prism','cinder','valley','thread']
def text(n): return ' '.join(random.choice(words) + ('.' if i % 13 == 12 else '') for i in range(n))
def tok(t):
    r = urllib.request.Request(base + '/tokenize', json.dumps({'model': 'dsv4-flash', 'prompt': t}).encode(), {'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(r, timeout=60))['count']
n = target
t = text(n); c = tok(t); n = int(n * target / c); t = text(n); c = tok(t)
body = json.dumps({'model': 'dsv4-flash', 'prompt': t, 'max_tokens': 8, 'temperature': 0, 'stream': True}).encode()
start = time.time()
resp = urllib.request.urlopen(urllib.request.Request(base + '/v1/completions', body, {'Content-Type': 'application/json'}), timeout=900)
first = None
for line in resp:
    if line.startswith(b'data: ') and b'[DONE]' not in line and first is None:
        first = time.time() - start
print(json.dumps(dict(base=base, prompt_tokens=c, ttft_s=round(first, 2), total_s=round(time.time() - start, 2), prefill_tok_s=round(c / first, 1))))
