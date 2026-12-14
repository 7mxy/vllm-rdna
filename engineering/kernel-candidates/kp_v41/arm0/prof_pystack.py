import gzip, json, sys, collections, glob, bisect
f = sorted(glob.glob(sys.argv[1] + '/*rank0*.json.gz'))[-1]
ev = json.load(gzip.open(f, 'rt'))['traceEvents']
corr = {}
for e in ev:
    if e.get('ph') == 'X' and e.get('cat') == 'kernel':
        c = e.get('args', {}).get('correlation')
        if c is not None: corr[c] = (e['name'], e.get('dur', 0))
py = collections.defaultdict(list)
for e in ev:
    if e.get('ph') == 'X' and e.get('cat') == 'python_function':
        py[e['tid']].append(e)
for t in py: py[t].sort(key=lambda e: e['ts'])
starts = {t: [e['ts'] for e in v] for t, v in py.items()}
agg = collections.Counter(); cnt = collections.Counter()
for l in ev:
    if not (l.get('ph') == 'X' and l.get('cat') == 'cuda_runtime'): continue
    k = corr.get(l.get('args', {}).get('correlation'))
    if not k or not (k[0].startswith('Cijk') or k[0].startswith('nccl')): continue
    v = py.get(l['tid'], []); s = starts.get(l['tid'], [])
    i = bisect.bisect_right(s, l['ts']) - 1; frames = []
    j = i
    while j >= 0 and len(frames) < 60:
        e = v[j]
        if e['ts'] <= l['ts'] <= e['ts'] + e.get('dur', 0):
            frames.append(e['name'])
        if l['ts'] - e['ts'] > 3e6: break
        j -= 1
    # pick innermost vllm model frame
    pick = next((fr for fr in frames if '/vllm/models/' in fr or 'kp_v41' in fr or 'fused_moe' in fr), frames[0] if frames else '?')
    pick2 = next((fr for fr in frames if fr is not pick and ('/vllm/models/' in fr)), '')
    key = (k[0][:14], pick.split('/vllm/')[-1][:70], pick2.split('/vllm/')[-1][:60])
    agg[key] += k[1]; cnt[key] += 1
for key, us in agg.most_common(25):
    print('%8.1f ms x%-5d %s | %s | %s' % (us / 1e3, cnt[key], *key))
