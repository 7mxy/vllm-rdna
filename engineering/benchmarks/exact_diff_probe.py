"""Bit-exactness A/B: replay each captured reference prompt against the window server (temp 0, greedy) and
compare the completion byte-for-byte to prod's captured greedy output. Exit 0 only if ALL match
(candidate == prod below 200K across varied context lengths), else 1."""
import json, os, sys, urllib.request
BASE = sys.argv[1] if len(sys.argv) > 1 else os.environ.get('PROBE_BASE', 'http://127.0.0.1:18321')
SP = '/tmp/claude-1000/-home-m-projects/0eeeda67-2618-59e9-9fc2-94aceae5d602/scratchpad'


def complete(prompt, n=128):
    b = {'model': 'dsv4-flash', 'prompt': prompt, 'max_tokens': n, 'temperature': 0, 'seed': 0}
    r = urllib.request.urlopen(urllib.request.Request(BASE + '/v1/completions', json.dumps(b).encode(),
        {'Content-Type': 'application/json'}), timeout=900).read()
    return json.loads(r)['choices'][0]['text']


keys = json.load(open(SP + '/exact_prompt_keys.json'))
results = {}
all_match = True
for k in keys:
    prompt = open('%s/exact_%s_prompt.txt' % (SP, k)).read()
    ref = open('%s/exact_%s_ref.txt' % (SP, k)).read()
    cand = complete(prompt)
    m = cand == ref
    all_match = all_match and m
    results[k] = dict(match=m, ref_len=len(ref), cand_len=len(cand),
                      equal_prefix=len(os.path.commonprefix([ref, cand])), cand_head=cand[:80])
    print('EXACT_DIFF %-6s match=%s equal_prefix=%d/%d' % (k, m, len(os.path.commonprefix([ref, cand])), len(ref)), flush=True)
out = os.environ.get('ARM_OUT', '.')
json.dump(dict(all_match=all_match, results=results), open(os.path.join(out, 'exact-diff.json'), 'w'), indent=1)
print('EXACT_DIFF ALL_MATCH=%s' % all_match, flush=True)
sys.exit(0 if all_match else 1)
