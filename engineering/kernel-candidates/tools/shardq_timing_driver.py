"""Prefill TTFT timer. Sends one COLD prompt per size (unique prefix -> no prefix-cache sharing),
max_tokens=1 so wall ~= prefill time. Usage: shardq_timing_driver.py <base_url> <tag>. LENS env (token-ish
word counts). Prints 'TIMING <tag> len~L prompt_tokens=N wall=S'."""
import json, os, sys, time, urllib.request, uuid

BASE = sys.argv[1]
TAG = sys.argv[2] if len(sys.argv) > 2 else 'x'
LENS = [int(x) for x in os.environ.get('LENS', '12000,47000').split(',')]


def comp(prompt, n=1):
    b = {'model': 'dsv4-flash', 'prompt': prompt, 'max_tokens': n, 'temperature': 0, 'seed': 0}
    r = urllib.request.urlopen(urllib.request.Request(
        BASE + '/v1/completions', json.dumps(b).encode(), {'Content-Type': 'application/json'}), timeout=1800).read()
    return json.loads(r)


for L in LENS:
    pre = 'uniq%s' % uuid.uuid4().hex  # unique -> defeats prefix caching across configs/sizes
    prompt = pre + ' ' + ' '.join('tok%d' % i for i in range(L))
    t0 = time.time()
    try:
        res = comp(prompt)
        u = res.get('usage', {})
        print('TIMING %s len~%d prompt_tokens=%s wall=%.2f'
              % (TAG, L, u.get('prompt_tokens', '?'), time.time() - t0), flush=True)
    except Exception as e:
        print('TIMING %s len~%d ERROR %r' % (TAG, L, repr(e)[:150]), flush=True)
    time.sleep(1)
