#!/usr/bin/env python3
"""DFly2 probe window client: python3 -I window_dfly2.py BASE DUMP_DIR OUT_JSON

Phase W1 (generation, DSpark k=3 live): 16 multi_decode prompts (raw /v1/completions, 400 greedy tokens,
ignore_eos, exactly as moe-bench/multi_decode.py) + 2 long code prompts (long_probe.py src8k/src20k, chat, 500
greedy tokens), one at a time. Records prompt/completion token ids and the per-request DSpark acceptance from the
/metrics counter deltas (no other traffic on the lab port).
Phase W2 (dump): touch DUMP_DIR/ARMED, re-send prompt_ids + completion_ids as ONE token prompt, max_tokens=1
(prefill only; prefix caching must be off), record which st*.safetensors step files each sample produced."""
import json, os, re, sys, time, urllib.request

B = sys.argv[1]
if len(sys.argv) == 3:  # window_tune CORRECTNESS_DRIVER: BASE OUT_JSON, dump dir from env
    DUMP, OUTJ = os.environ['DFLY2_DUMP_DIR'], sys.argv[2]
else:
    DUMP, OUTJ = sys.argv[2], sys.argv[3]
P = ['Explain how TCP congestion control works, with slow start and fast recovery.', 'Write a Python function that parses a CSV file and computes per-column statistics, with tests.',
     'Describe the causes and consequences of the French Revolution.', 'Write a Go HTTP server with graceful shutdown and structured logging.',
     'Explain the difference between processes and threads in operating systems.', 'Write a Rust implementation of a binary search tree with insert, delete and iteration.',
     'Summarize the plot of a heist movie of your own invention in detail.', 'Write a SQL schema for a library system and example queries.',
     'Explain gradient descent and backpropagation to a new engineer.', 'Write a bash script that backs up a directory with rotation and logging.',
     'Describe how a modern CPU pipeline handles branch misprediction.', 'Write a React component for a sortable, filterable table.',
     'Explain how vaccines train the immune system.', 'Write a C function to reverse a linked list and explain the pointer manipulation.',
     'Describe a day in the life of a lighthouse keeper in 1900.', 'Write unit tests in pytest for a function that validates email addresses.']
LD = '/opt/deepseek-v41/ar-opt/finetune/longprompts'
LQ = {'src8k.py': 'Above are two Python modules. Explain in detail how TextWrapper splits and wraps a paragraph, then how shlex tokenizes posix input, citing the methods involved.',
      'src20k.py': 'Above is a Python module. Explain in detail how SequenceMatcher.find_longest_match and get_matching_blocks work, including the junk and autojunk heuristics.'}
N_SHORT = int(os.environ.get('N_SHORT', '400'))
N_LONG = int(os.environ.get('N_LONG', '500'))


def log(m):
    print(time.strftime('%H:%M:%S'), m, flush=True)


def post(path, body, timeout=3600):
    r = urllib.request.Request(B + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    return json.loads(urllib.request.urlopen(r, timeout=timeout).read())


def spec_counters():
    txt = urllib.request.urlopen(B + '/metrics', timeout=30).read().decode()
    c = {'drafts': 0.0, 'draft_tokens': 0.0, 'accepted': 0.0, 'pos': {}}
    for line in txt.splitlines():
        if line.startswith('#'):
            continue
        m = re.match(r'(vllm:spec_decode_[a-z_]+)(\{[^}]*\})?\s+([0-9.eE+-]+)$', line)
        if not m:
            continue
        name, labels, v = m.group(1), m.group(2) or '', float(m.group(3))
        if name == 'vllm:spec_decode_num_drafts_total':
            c['drafts'] += v
        elif name == 'vllm:spec_decode_num_draft_tokens_total':
            c['draft_tokens'] += v
        elif name == 'vllm:spec_decode_num_accepted_tokens_total':
            c['accepted'] += v
        elif name == 'vllm:spec_decode_num_accepted_tokens_per_pos_total':
            p = int(re.search(r'position="(\d+)"', labels).group(1))
            c['pos'][p] = c['pos'].get(p, 0.0) + v
    return c


def delta(a, b):
    d = {k: b[k] - a[k] for k in ('drafts', 'draft_tokens', 'accepted')}
    d['pos'] = {p: b['pos'].get(p, 0.0) - a['pos'].get(p, 0.0) for p in sorted(b['pos'])}
    n = d['drafts']
    if n > 0:
        d['mean_len'] = round(1 + d['accepted'] / n, 4)
        d['per_pos'] = [round(d['pos'][p] / n, 4) for p in sorted(d['pos'])]
    return d


res = {'samples': []}
try:
    res = json.load(open(OUTJ))
except Exception:
    pass
done = {s['name'] for s in res['samples']}

# ---- W1 generation
if os.environ.get('SKIP_GEN') != '1':
    for i, p in enumerate(P):
        name = 'p%02d' % i
        if name in done:
            continue
        c0 = spec_counters(); t0 = time.time()
        o = post('/v1/completions', dict(model='dsv4-flash', prompt=p, max_tokens=N_SHORT, temperature=0, ignore_eos=True, return_token_ids=True))
        dt = time.time() - t0; c1 = spec_counters()
        ch = o['choices'][0]
        s = dict(name=name, kind='short', prompt_ids=ch.get('prompt_token_ids') or o.get('prompt_token_ids'), completion_ids=ch['token_ids'],
                 secs=round(dt, 2), tok_s=round(len(ch['token_ids']) / dt, 2), dspark=delta(c0, c1))
        res['samples'].append(s); json.dump(res, open(OUTJ, 'w'))
        log('%s %d+%d tok %.1f tok/s dspark %s %s' % (name, len(s['prompt_ids']), len(s['completion_ids']), s['tok_s'], s['dspark'].get('mean_len'), s['dspark'].get('per_pos')))
    for f, q in LQ.items():
        name = 'long-' + f.split('.')[0]
        if name in done:
            continue
        prompt = '```python\n' + open(os.path.join(LD, f)).read() + '\n```\n\n' + q
        c0 = spec_counters(); t0 = time.time()
        o = post('/v1/chat/completions', dict(model='dsv4-flash', messages=[dict(role='user', content=prompt)], max_tokens=N_LONG, temperature=0, return_token_ids=True))
        dt = time.time() - t0; c1 = spec_counters()
        ch = o['choices'][0]
        pids = o.get('prompt_token_ids') or ch.get('prompt_token_ids')
        s = dict(name=name, kind='long', prompt_ids=pids, completion_ids=ch['token_ids'], secs=round(dt, 2), dspark=delta(c0, c1))
        res['samples'].append(s); json.dump(res, open(OUTJ, 'w'))
        log('%s %d+%d tok %.1fs dspark %s %s' % (name, len(pids), len(s['completion_ids']), dt, s['dspark'].get('mean_len'), s['dspark'].get('per_pos')))

# ---- W2 dump (prefill only)
if os.environ.get('SKIP_DUMP') != '1':
    os.makedirs(DUMP, exist_ok=True)
    open(os.path.join(DUMP, 'ARMED'), 'w').close()
    try:
        for s in res['samples']:
            if s.get('dump_files'):
                continue
            before = set(os.listdir(DUMP))
            ids = s['prompt_ids'] + s['completion_ids']
            t0 = time.time()
            o = post('/v1/completions', dict(model='dsv4-flash', prompt=ids, max_tokens=1, temperature=0))
            time.sleep(1.0)
            new = sorted(x for x in set(os.listdir(DUMP)) - before if x.startswith('st'))
            s['dump_files'] = new; s['dump_secs'] = round(time.time() - t0, 1)
            json.dump(res, open(OUTJ, 'w'))
            log('dump %s %d tok -> %d step files %.1fs' % (s['name'], len(ids), len(new), s['dump_secs']))
    finally:
        os.remove(os.path.join(DUMP, 'ARMED'))
json.dump(res, open(OUTJ, 'w'))
log('done')
if os.environ.get('DFLY2_RESULT'):
    json.dump(res, open(os.environ['DFLY2_RESULT'], 'w'))
