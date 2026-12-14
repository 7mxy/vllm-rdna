"""Teacher-forced perplexity on fixed local texts (prompt_logprobs). usage: ppl.py BASE OUT.json
Reports per text: tokens, mean NLL, ppl, top-1 hit rate. Same texts every run -> comparable across builds/modes."""
import json, math, sys, urllib.request
B, OUT = sys.argv[1], sys.argv[2]
SRC = [('gpl3', '/usr/share/common-licenses/GPL-3', 9000),
       ('code', '/opt/deepseek-v41/vllm-rdna/vllm/utils/argparse_utils.py', 12000),
       ('prose', '/opt/deepseek-v41/splitk/STAGE-F-GRAPH-COMPATIBILITY.md', 9000)]
res = []
for name, path, nbytes in SRC:
    txt = open(path, encoding='utf-8', errors='replace').read()[:nbytes]
    body = dict(model='dsv4-flash', prompt=txt, max_tokens=1, temperature=0, prompt_logprobs=1, return_token_ids=True)
    r = urllib.request.Request(B + '/v1/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    o = json.load(urllib.request.urlopen(r, timeout=3600))
    c = o['choices'][0]; pl = c['prompt_logprobs']; toks = c.get('prompt_token_ids') or o.get('prompt_token_ids')
    assert toks is not None and len(toks) == len(pl), (toks is None, len(pl))
    nll, top1, n, miss = 0.0, 0, 0, 0
    for i, d in enumerate(pl):
        if not d:
            continue
        e = d.get(str(toks[i])) or d.get(toks[i])
        if e is None:
            miss += 1; continue
        nll -= e['logprob']; n += 1; top1 += int(e.get('rank') == 1)
    res.append(dict(text=name, tokens=n, missing=miss, mean_nll=round(nll / max(n, 1), 5), ppl=round(math.exp(nll / max(n, 1)), 3), top1=round(top1 / max(n, 1), 4)))
    print('PPL', json.dumps(res[-1]), flush=True)
json.dump(res, open(OUT, 'w'), indent=1)
