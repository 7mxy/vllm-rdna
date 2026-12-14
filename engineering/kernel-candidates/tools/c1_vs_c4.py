"""c1 vs c4 exactness: SAME frozen prompt at concurrency 1 and 4, temperature 0.

Usage: c1_vs_c4.py <base_url> <out.json> [target_tokens] [max_tokens]
Compares generated text and (if the server returns it) token_ids.
"""
import json
import random
import sys
import threading
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:18320'
OUT = sys.argv[2] if len(sys.argv) > 2 else '/tmp/c1vsc4.json'
TARGET = int(sys.argv[3]) if len(sys.argv) > 3 else 8000
MAXTOK = int(sys.argv[4]) if len(sys.argv) > 4 else 128

WORDS = ['ledger', 'harbor', 'signal', 'copper', 'meadow', 'vector', 'orbit', 'lantern', 'quartz', 'river', 'module', 'anchor',
         'prism', 'cinder', 'valley', 'thread']


def post(path, body, timeout=900):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    return urllib.request.urlopen(req, timeout=timeout)


def ntok(text):
    return json.load(post('/tokenize', {'model': 'dsv4-flash', 'prompt': text}, 60))['count']


def make_prompt(seed, target):
    rng = random.Random(seed)

    def make(n):
        body = ' '.join(rng.choice(WORDS) + ('.' if i % 13 == 12 else '') for i in range(n))
        return ('Below is a log of code words.\n\n' + body +
                '\n\nQuestion: which word appears most often in the log above, and what are the last five words? Answer briefly.\n')
    n = target
    text = make(n)
    rng = random.Random(seed)
    n = int(n * target / ntok(text))
    rng = random.Random(seed)
    text = make(n)
    return text, ntok(text)


def one(prompt, want_ids=True):
    body = {'model': 'dsv4-flash', 'prompt': prompt, 'max_tokens': MAXTOK, 'temperature': 0}
    if want_ids:
        body['return_token_ids'] = True
    t0 = time.time()
    try:
        r = json.load(post('/v1/completions', body))
    except Exception as exc:
        if want_ids:
            return one(prompt, want_ids=False)
        return {'error': repr(exc), 'dt': round(time.time() - t0, 2)}
    ch = r['choices'][0]
    return {'text': ch.get('text'), 'token_ids': ch.get('token_ids'), 'finish': ch.get('finish_reason'),
            'dt': round(time.time() - t0, 2)}


def gen(prompt, n):
    results = [None] * n

    def worker(i):
        results[i] = one(prompt)

    ts = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    return results


def main():
    prompt, nprompt = make_prompt(101, TARGET)
    print('prompt_tokens', nprompt)
    c1 = gen(prompt, 1)[0]
    c4 = gen(prompt, 4)
    eq_text = [r.get('text') == c1.get('text') for r in c4]
    ids = c1.get('token_ids')
    eq_ids = [r.get('token_ids') == ids for r in c4] if ids else None
    print('c1 finish/dt', c1.get('finish'), c1.get('dt'), 'ids', None if not ids else len(ids))
    print('c4 finish/dt', [(r.get('finish'), r.get('dt')) for r in c4])
    print('c4==c1 text', eq_text)
    print('c4==c1 ids ', eq_ids)
    json.dump({'prompt_tokens': nprompt, 'target': TARGET, 'max_tokens': MAXTOK,
               'c1': c1, 'c4': c4, 'eq_text': eq_text, 'eq_ids': eq_ids}, open(OUT, 'w'), indent=1)
    print('wrote', OUT)


if __name__ == '__main__':
    main()
