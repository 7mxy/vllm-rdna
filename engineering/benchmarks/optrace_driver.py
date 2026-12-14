"""FT55 op-trace driver: a few c1 chat requests so the eager server passes the traced decode forward; records timing only."""
import json, sys, time, urllib.request
base, out = sys.argv[1:3]
res = []
for i in range(3):
    body = json.dumps(dict(model='dsv4-flash', messages=[dict(role='user', content='Write a detailed explanation of how a hash map works, part %d.' % i)],
                           max_tokens=256, temperature=0)).encode()
    t = time.time()
    r = json.loads(urllib.request.urlopen(urllib.request.Request(base + '/v1/chat/completions', body, {'Content-Type': 'application/json'}), timeout=900).read())
    res.append(dict(s=round(time.time() - t, 1), toks=r['usage']['completion_tokens']))
json.dump(dict(optrace=res), open(out, 'w'))
print(res)
