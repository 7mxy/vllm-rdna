"""Concurrency-usability driver (2026-12-12, project owner: "I need c2 and c4 to be usable").
Measures how running decode streams behave when a long new prompt arrives mid-stream.
Scenarios (each: decoders start, settle 20 s, then long prompt(s) arrive):
  c2:      1 decoder + 1 long prompt
  c4:      3 decoders + 1 long prompt
  c4x2:    2 decoders + 2 long prompts arriving together (queueing / PCHUNK)
Per decoder: steady tok/s before arrival, tok/s and max inter-token gap during the long prefill window, tok/s after.
Per long prompt: TTFT. usage: BASE OUT [long_tokens]"""
import json, os, random, sys, threading, time, urllib.request
from pathlib import Path

B, OUT = sys.argv[1], sys.argv[2]
LONG_TOK = int(sys.argv[3]) if len(sys.argv) > 3 else 32000
SRC = Path('/opt/deepseek-v41/kernels/kp_v41')
CORPUS = ''.join(p.read_text(errors='ignore') for p in sorted(SRC.glob('kp_v41_*.py')))
DEC_PROMPTS = [  # long answers wanted: decoders must outlive the prefill window
    'Write a complete Python implementation of a thread-safe LRU cache with TTL expiry, with docstrings and unit tests.',
    'Write a Go HTTP server with rate limiting middleware, graceful shutdown and structured logging. Explain each part.',
    'Implement a red-black tree in C++ with insert, delete and iteration, and explain the rebalancing cases in comments.',
]


def stream(prompt, max_tokens, rec):
    body = {"model": "dsv4-flash", "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True, "continuous_usage_stats": True}}
    req = urllib.request.Request(B + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    rec['t_send'] = time.monotonic(); rec['samples'] = []
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            for line in r:
                line = line.strip()
                if not line.startswith(b"data:") or line.endswith(b"[DONE]"):
                    continue
                u = json.loads(line[5:]).get("usage")
                if u and u["completion_tokens"] > (rec['samples'][-1][1] if rec['samples'] else 0):
                    rec['samples'].append((time.monotonic(), u["completion_tokens"]))
    except Exception as e:
        rec['error'] = repr(e)


def long_prompt(tag):
    # unique prefix -> no prefix-cache hit; ~3.6 chars/token for code
    nonce = '%s-%08x' % (tag, random.getrandbits(32))
    text = (CORPUS * 8)[:int(LONG_TOK * 3.6)]
    return 'Session %s. Summarise what the following code does, module by module, in 5 bullet points.\n\n%s' % (nonce, text)


def window_stats(samples, t0, t1):
    pts = [(t, c) for t, c in samples if t0 <= t <= t1]
    prev = [c for t, c in samples if t < t0]
    c0 = prev[-1] if prev else 0
    toks = (pts[-1][1] - c0) if pts else 0
    ts = [t0] + [t for t, _ in pts] + [t1]
    gap = max(b - a for a, b in zip(ts, ts[1:])) if len(ts) > 1 else t1 - t0
    return {'tok_s': round(toks / max(t1 - t0, 1e-6), 2), 'max_gap_s': round(gap, 2), 'tokens': toks}


def scenario(name, n_dec, n_long):
    decs = [{} for _ in range(n_dec)]; longs = [{} for _ in range(n_long)]
    th = [threading.Thread(target=stream, args=(DEC_PROMPTS[i % 3] + ' (variant %d)' % i, 4000, decs[i])) for i in range(n_dec)]
    for t in th: t.start()
    time.sleep(20)
    t_arr = time.monotonic()
    lt = [threading.Thread(target=stream, args=(long_prompt('%s%d' % (name, j)), 64, longs[j])) for j in range(n_long)]
    for t in lt: t.start()
    for t in lt: t.join()
    t_first = max((l['samples'][0][0] if l.get('samples') else time.monotonic()) for l in longs)
    time.sleep(15)
    t_after = time.monotonic()
    for t in th: t.join()
    res = {'scenario': name, 'long_tokens': LONG_TOK,
           'ttft_s': [round(l['samples'][0][0] - l['t_send'], 2) if l.get('samples') else None for l in longs],
           'errors': [d.get('error') for d in decs + longs if d.get('error')], 'decoders': []}
    for d in decs:
        s = d.get('samples') or []
        res['decoders'].append({'before': window_stats(s, t_arr - 15, t_arr), 'during_prefill': window_stats(s, t_arr, t_first),
                                'after': window_stats(s, t_first, t_after)})
    print(json.dumps(res), flush=True)
    return res


out = {'scenarios': [scenario('c2', 1, 1), scenario('c4', 3, 1), scenario('c4x2', 2, 2)]}
json.dump(out, open(OUT, 'w'), indent=1)
errs = sum(len(s['errors']) for s in out['scenarios'])
print('STALL done, errors', errs, flush=True)
sys.exit(1 if errs else 0)
