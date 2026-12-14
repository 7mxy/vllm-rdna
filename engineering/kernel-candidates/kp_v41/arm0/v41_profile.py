import os
"""Profile a few V4.1 decode steps: warm request, /start_profile, 1 request (prompt ~40 tok, 12 new tokens), /stop_profile."""
import json, sys, time, urllib.request
B = sys.argv[1]
def post(path, body=None, timeout=1800):
    r = urllib.request.Request(B + path, json.dumps(body or {}).encode(), {'Content-Type': 'application/json'})
    return urllib.request.urlopen(r, timeout=timeout).read()
msg = dict(model='dsv4-flash', messages=[dict(role='user', content='Explain how a B-tree differs from an LSM tree.')], max_tokens=12, min_tokens=12, temperature=0)
if os.environ.get('PROF_PROMPT_ITEMS'):
    _n = int(os.environ['PROF_PROMPT_ITEMS']); msg['messages'][0]['content'] = '\n'.join('item %d: %d' % (i + 1, (i * 7919) % 900 + 100) for i in range(_n)) + '\nSummarise.'; msg['max_tokens'] = msg['min_tokens'] = 2
post('/v1/chat/completions', msg)
import os, threading
conc = int(os.environ.get('PROF_CONC', '1'))
post('/start_profile'); t = time.time()
th = [threading.Thread(target=post, args=('/v1/chat/completions', msg)) for _ in range(conc)]
[x.start() for x in th]; [x.join() for x in th]
dt = time.time() - t
post('/stop_profile')
print('PROFILED 12-token decode request in %.2fs' % dt, flush=True)
