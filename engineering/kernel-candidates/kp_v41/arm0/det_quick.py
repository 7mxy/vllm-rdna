import json, sys, urllib.request
B, OUT = sys.argv[1], sys.argv[2]
P = ['The capital of France is', 'def quicksort(arr):\n', 'In 1969, the first humans to walk on the Moon were']
def post(b):
    r = urllib.request.Request(B + '/v1/completions', json.dumps(b).encode(), {'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(r, timeout=600))['choices'][0]
res = []
for rep in range(2):
    for p in P:
        c = post(dict(model='dsv4-flash', prompt=p, max_tokens=24, temperature=0, logprobs=1))
        res.append(dict(rep=rep, p=p, text=c['text'], lp=c['logprobs']['token_logprobs']))
        print(json.dumps(dict(rep=rep, p=p[:30], text=c['text'])), flush=True)
same = all(res[i]['text'] == res[i + 3]['text'] and res[i]['lp'] == res[i + 3]['lp'] for i in range(3))
print('DETERMINISM bitwise logprobs equal across 2 runs:', same, flush=True)
json.dump(res, open(OUT, 'w'), indent=1)
