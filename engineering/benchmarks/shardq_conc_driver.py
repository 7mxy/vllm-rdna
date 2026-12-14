"""Concurrent mixed-length cold prefills (+ decode overlap) to exercise multi-request prefill chunks under the
ShardQ self-check. Usage: shardq_conc_driver.py <base_url>. Prints CONC lines."""
import json, sys, threading, time, urllib.request, uuid
BASE = sys.argv[1]


def comp(L, n, tag):
    prompt = 'uniq%s ' % uuid.uuid4().hex + ' '.join('w%d' % (i * 7 % 997) for i in range(L))
    b = {'model': 'dsv4-flash', 'prompt': prompt, 'max_tokens': n, 'temperature': 0, 'seed': 0}
    t0 = time.time()
    try:
        r = json.loads(urllib.request.urlopen(urllib.request.Request(
            BASE + '/v1/completions', json.dumps(b).encode(), {'Content-Type': 'application/json'}), timeout=900).read())
        print('CONC %s len~%d prompt_tokens=%s wall=%.1f' % (tag, L, r['usage']['prompt_tokens'], time.time() - t0), flush=True)
    except Exception as e:
        print('CONC %s ERROR %r' % (tag, repr(e)[:150]), flush=True)


ths = []
for i, (L, n, delay) in enumerate([(2500, 64, 0), (1200, 96, 0.5), (3300, 32, 1.0), (700, 128, 4.0)]):
    t = threading.Thread(target=lambda L=L, n=n, d=delay, i=i: (time.sleep(d), comp(L, n, 'r%d' % i)))
    t.start(); ths.append(t)
for t in ths:
    t.join()
