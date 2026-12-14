"""Prefix-cache exactness + TTFT probe. usage: prefix_ab.py BASE OUT [REF.json]
Cases (greedy, 48 tokens, logprobs): for N in ~2K, ~32K, ~100K tokens: A = prefix_N + suffixA (sent twice: cold, then full repeat),
B = prefix_N + suffixB (partial hit after A). Records TTFT (streamed first token), token text + logprobs. With REF (from a prefix-off
server on the same boot), compares every request bitwise; also reads vllm prefix-cache hit counters from /metrics."""
import hashlib, json, os, re, sys, time, urllib.request
B, OUT = sys.argv[1], sys.argv[2]
REF = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else None
src = open('/opt/deepseek-v41/rebase-evidence/moe-bench/multi_decode.py').read() + open('/opt/deepseek-v41/ar-opt/finetune/prefix_corpus_kp_v41_iq.txt').read()  # frozen 12-10: the live kp_v41_iq.py changes
words = src.split()


def prefix(n_words):
    out = []
    i = 0
    while len(out) < n_words:
        out.append(words[i % len(words)]); i += 1
    return ' '.join(out)


def run(prompt):
    body = dict(model='dsv4-flash', prompt=prompt, max_tokens=48, temperature=0, logprobs=1, stream=True)
    req = urllib.request.Request(B + '/v1/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    t0 = time.time(); ttft = None; text = ''; lps = []; toks = []
    with urllib.request.urlopen(req, timeout=7200) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith('data: ') or line == 'data: [DONE]':
                continue
            ch = json.loads(line[6:])['choices'][0]
            if ttft is None and ch.get('text'):
                ttft = time.time() - t0
            text += ch.get('text', '')
            lp = ch.get('logprobs') or {}
            toks += lp.get('tokens') or []; lps += lp.get('token_logprobs') or []
    return dict(ttft=round(ttft or -1, 2), total=round(time.time() - t0, 2), text=text, tokens=toks, logprobs=lps,
                sha=hashlib.sha256(json.dumps([toks, lps]).encode()).hexdigest()[:16])


def metrics():
    try:
        m = urllib.request.urlopen(B + '/metrics', timeout=30).read().decode()
    except Exception:
        return {}
    out = {}
    for k in ('vllm:prefix_cache_hits_total', 'vllm:prefix_cache_queries_total'):
        v = [float(x) for x in re.findall(r'^%s\{[^}]*\} ([0-9.e+]+)' % re.escape(k), m, re.M)]
        if v:
            out[k] = sum(v)
    return out


res = {'cases': []}
for n in tuple(int(x) for x in os.environ.get('PREFIX_SIZES', '1500,24000,75000').split(',')):
    p = prefix(n)
    for tag, prompt in (('A1', p + '\n\nQuestion: what does this code do? Answer:'), ('A2', p + '\n\nQuestion: what does this code do? Answer:'),
                        ('B', p + '\n\nQuestion: list three function names. Answer:')):
        m0 = metrics(); r = run(prompt); m1 = metrics()
        r.update(case='%d-%s' % (n, tag), hit_tokens=m1.get('vllm:prefix_cache_hits_total', 0) - m0.get('vllm:prefix_cache_hits_total', 0),
                 query_tokens=m1.get('vllm:prefix_cache_queries_total', 0) - m0.get('vllm:prefix_cache_queries_total', 0))
        if REF:
            ref = {c['case']: c for c in REF['cases']}.get(r['case'])
            r['same_as_ref'] = bool(ref and ref['sha'] == r['sha'])
        print(json.dumps({k: r[k] for k in ('case', 'ttft', 'total', 'sha', 'hit_tokens', 'query_tokens') + (('same_as_ref',) if REF else ())}), flush=True)
        res['cases'].append(r)
json.dump(res, open(OUT, 'w'), indent=1)
if REF:
    bad = [c['case'] for c in res['cases'] if not c.get('same_as_ref')]
    print('PREFIX_EXACT %d/%d %s' % (len(res['cases']) - len(bad), len(res['cases']), bad), flush=True)
    sys.exit(0 if not bad else 3)
