"""Decode speed on ordinary (non-repetitive) prompts, c1, with speculative acceptance from /metrics deltas.
Usage: real_decode_probe.py [base_url] [--stream-counts]"""
import json, re, sys, time, urllib.request
args = sys.argv[1:]
STREAM_COUNTS = '--stream-counts' in args
if STREAM_COUNTS:
    args.remove('--stream-counts')
BASE = args[0] if args else 'http://127.0.0.1:18320'
PROMPTS = ['Write a Python function that parses an nginx access log line into a dict, with error handling, and explain each step.',
           'Explain how a B-tree differs from an LSM tree for write-heavy workloads, with concrete trade-offs.',
           'Review this idea critically: caching JWT validation results in Redis keyed by token hash. List risks and mitigations.']


def metrics():
    text = urllib.request.urlopen(BASE + '/metrics', timeout=10).read().decode()
    get = lambda name: sum(float(m) for m in re.findall(r'^%s\{[^}]*\} ([0-9.e+]+)$' % re.escape(name), text, re.M))
    return get('vllm:spec_decode_num_drafts_total'), get('vllm:spec_decode_num_draft_tokens_total'), get('vllm:spec_decode_num_accepted_tokens_total')


rows = []
for prompt in PROMPTS:
    m0 = metrics()
    body = dict(model='dsv4-flash', messages=[dict(role='user', content=prompt)], max_tokens=400, temperature=0, stream=True,
                stream_options=dict(include_usage=True))
    if STREAM_COUNTS:
        body['stream_options']['continuous_usage_stats'] = True
    req = urllib.request.Request(BASE + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    first = None; usage = None
    counts = []
    for raw in urllib.request.urlopen(req, timeout=600):
        line = raw.decode('utf-8', 'replace').strip()
        if not line.startswith('data:') or line.endswith('[DONE]'):
            continue
        obj = json.loads(line[5:])
        usage = obj.get('usage') or usage
        if STREAM_COUNTS and obj.get('choices') and obj.get('usage'):
            count = obj['usage']['completion_tokens']
            if count > (counts[-1][1] if counts else 0):
                counts.append((time.monotonic_ns(), count))
        if obj.get('choices') and first is None:
            first = time.perf_counter()
    end = time.perf_counter(); m1 = metrics()
    drafts, draft_tokens, accepted = (b - a for a, b in zip(m0, m1))
    ct = usage['completion_tokens']
    rows.append(dict(completion_tokens=ct, decode_tok_s=round(ct / (end - first), 1), steps=int(drafts),
                     accept_rate=round(accepted / max(draft_tokens, 1), 3), tokens_per_step=round(ct / max(drafts, 1), 2),
                     ms_per_step=round((end - first) / max(drafts, 1) * 1e3, 1)))
    if STREAM_COUNTS:
        if len(counts) < 2 or counts[-1][1] != ct:
            raise RuntimeError('Incomplete per-chunk usage statistics')
        rows[-1]['stream_counts'] = counts
    print(json.dumps(rows[-1]), flush=True)
print('MEAN decode_tok_s %.1f accept %.2f tokens/step %.2f ms/step %.1f' % tuple(sum(r[k] for r in rows) / len(rows)
      for k in ('decode_tok_s', 'accept_rate', 'tokens_per_step', 'ms_per_step')))
