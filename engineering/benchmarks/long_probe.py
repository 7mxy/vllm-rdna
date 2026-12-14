"""Long-prompt exactness probe: python3 -I long_probe.py <base> <out.json> [ref.json]
Two frozen code prompts (~9K and ~22K tokens; longprompts/src8k.py, src20k.py) -> greedy 300 tokens with logprobs.
Prefill crosses many 1024-token chunks, so it checks that superchunk / replay-window prefill keeps prod's bits.
Compares token text sequence and logprobs to ref; exit 0 if identical (or no ref), 7 if not."""
import json, os, struct, sys, urllib.request
B, OUTJ = sys.argv[1], sys.argv[2]
REF = sys.argv[3] if len(sys.argv) > 3 else None
if REF:
    with open(REF) as reference:
        ref = json.load(reference)
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'longprompts')
Q = {'src8k.py': 'Above are two Python modules. Explain in detail how TextWrapper splits and wraps a paragraph, then how shlex tokenizes posix input, citing the methods involved.',
     'src20k.py': 'Above is a Python module. Explain in detail how SequenceMatcher.find_longest_match and get_matching_blocks work, including the junk and autojunk heuristics.'}
res = {}
for f, q in Q.items():
    prompt = '```python\n' + open(os.path.join(D, f)).read() + '\n```\n\n' + q
    body = dict(model='dsv4-flash', messages=[dict(role='user', content=prompt)], max_tokens=300, temperature=0, logprobs=True, top_logprobs=1)
    r = urllib.request.Request(B + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    o = json.loads(urllib.request.urlopen(r, timeout=1800).read())
    c = o['choices'][0]
    lp = (c.get('logprobs') or {}).get('content') or []
    res[f] = dict(prompt_tokens=o['usage']['prompt_tokens'], tokens=[t['token'] for t in lp], logprobs=[t['logprob'] for t in lp],
                  text=(c['message'].get('content') or '') + '\n<reasoning>' + (c['message'].get('reasoning_content') or c['message'].get('reasoning') or ''))
    print(f, res[f]['prompt_tokens'], len(lp), flush=True)
rc = 0
if REF:
    cmp = {}
    for f in res:
        a, b = res[f], ref[f]
        token_pairs = zip(a['tokens'], b['tokens'])
        first_diff = next((i for i, (x, y) in enumerate(token_pairs) if x != y), None)
        if first_diff is None and len(a['tokens']) != len(b['tokens']):
            first_diff = min(len(a['tokens']), len(b['tokens']))
        a_lp, b_lp = a['logprobs'], b['logprobs']
        logprob_same = struct.pack(f'!{len(a_lp)}d', *a_lp) == struct.pack(f'!{len(b_lp)}d', *b_lp)
        cmp[f] = dict(text_same=a['text'] == b['text'], first_token_diff=first_diff,
                      prompt_tokens_same=a['prompt_tokens'] == b['prompt_tokens'],
                      logprob_bitwise=bool(b_lp) and logprob_same,
                      max_lp_diff=max((abs(x - y) for x, y in zip(a_lp, b_lp)), default=None))
        if first_diff is not None or not all(cmp[f][key] for key in ('text_same', 'prompt_tokens_same', 'logprob_bitwise')):
            rc = 7
    res['compare'] = cmp; print(json.dumps(cmp), flush=True)
json.dump(res, open(OUTJ, 'w'))
sys.exit(rc)
