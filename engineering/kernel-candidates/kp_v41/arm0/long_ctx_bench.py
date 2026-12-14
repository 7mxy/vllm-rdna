"""Concurrent long-context bench: N streams, each a ~T-token labelled-number list with a recall question, streamed.
Reports per stream: prompt tokens, TTFT (prefill incl. queueing), decode tok/s after first token, recall correct.
usage: long_ctx_bench.py BASE OUT.json N_STREAMS TARGET_TOKENS [GEN_TOKENS]"""
import json, os, random, sys, threading, time, urllib.request
if os.path.exists("/opt/deepseek-v41/rebase-evidence/SKIP_LONGCTX"):
    print("LONGCTX skipped (SKIP_LONGCTX flag)", flush=True); sys.exit(0)
base, out, n, target = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
gen = int(sys.argv[5]) if len(sys.argv) > 5 else 256
TOK_PER_ITEM = 8.0   # 'item 12345: 678\n' ~ 7-8 tokens


def build(seed):
    rng = random.Random(seed)
    k = int(target / TOK_PER_ITEM)
    vals = [rng.randint(100, 999) for _ in range(k)]
    qs = [int(k * f) for f in (0.03, 0.5, 0.97)]
    body = '\n'.join('item %d: %d' % (i + 1, v) for i, v in enumerate(vals))
    q = ' '.join('item %d' % (i + 1) for i in qs)
    prompt = body + '\n\nAnswer first with the values of %s, as "a, b, c". Then write a long story.\nAnswer:' % q
    return prompt, [str(vals[i]) for i in qs]


res = [None] * n


def run(i):
    prompt, ans = build(4242 + i + (7 if target != int(sys.argv[4]) else 0))
    req = urllib.request.Request(base + '/v1/completions', json.dumps(dict(model='dsv4-flash', prompt=prompt, max_tokens=gen, temperature=0,
                                 ignore_eos=True, stream=True, stream_options=dict(include_usage=True))).encode(), {'Content-Type': 'application/json'})
    t0 = time.time(); first = None; text = ''; usage = None; ntok = 0
    with urllib.request.urlopen(req, timeout=7200) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith('data:') or line == 'data: [DONE]':
                continue
            d = json.loads(line[5:])
            if d.get('usage'):
                usage = d['usage']
            for c in d.get('choices') or []:
                if c.get('text'):
                    if first is None:
                        first = time.time()
                    text += c['text']; ntok += 1
    t1 = time.time()
    head = text[:60]
    res[i] = dict(stream=i, prompt_tokens=(usage or {}).get('prompt_tokens'), completion_tokens=(usage or {}).get('completion_tokens'),
                  ttft_s=round(first - t0, 1) if first else None, decode_tok_s=round(((usage or {}).get('completion_tokens', ntok) - 1) / max(t1 - first, 1e-3), 2) if first else None,
                  expected=ans, head=head, recall=sum(a in head for a in ans))
    print('STREAM', json.dumps(res[i]), flush=True)


import os
gate_tok = int(os.environ.get('LONGCTX_GATE_TOK', '150000'))
gate = None
if n > 1 and gate_tok:
    # Stage 1 (project owner 18:30Z): prove a single request works past 128K before the long concurrent run.
    _t = target; target = gate_tok; res = [None]
    run(0); gate = res[0]; target = _t
    print('GATE', json.dumps(gate), flush=True)
    if not gate or gate.get('recall', 0) < 3:
        json.dump(dict(gate=gate, aborted='c1 gate failed'), open(out, 'w'), indent=1)
        print('LONGCTX', json.dumps(dict(gate_failed=True)), flush=True); sys.exit(2)
res = [None] * n
ts = [threading.Thread(target=run, args=(i,)) for i in range(n)]
t0 = time.time()
[t.start() for t in ts]; [t.join() for t in ts]
summary = dict(n=n, target=target, gate=gate, wall_s=round(time.time() - t0, 1), streams=res)
json.dump(summary, open(out, 'w'), indent=1)
print('LONGCTX', json.dumps({k: v for k, v in summary.items() if k != 'streams'}), flush=True)
