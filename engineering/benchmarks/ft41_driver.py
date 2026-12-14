"""FT41 lookahead probe driver (eager): 3 coding prompts c1 (300 tokens) then the 3 at c2. usage: BASE OUT"""
import json, os, sys, time, urllib.request, concurrent.futures as cf
B, OUT = sys.argv[1], sys.argv[2]
F = os.path.dirname(os.path.abspath(__file__))
P = json.load(open(F + '/C1-step0/prompts.json'))
def ask(p):
    t = time.time()
    r = urllib.request.Request(B + '/v1/chat/completions', json.dumps({'model': m, 'messages': [{'role': 'user', 'content': p}],
        'max_tokens': 300, 'temperature': 0, 'ignore_eos': True}).encode(), {'Content-Type': 'application/json'})
    d = json.load(urllib.request.urlopen(r, timeout=3600)); return d['usage']['completion_tokens'], time.time() - t
m = json.load(urllib.request.urlopen(B + '/v1/models'))['data'][0]['id']
res = {'c1': [ask(p) for p in P]}
with cf.ThreadPoolExecutor(2) as ex:
    res['c2'] = list(ex.map(ask, P[:2]))
json.dump(res, open(OUT, 'w')); print('FT41', res, flush=True)
