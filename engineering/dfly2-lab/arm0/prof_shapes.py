import gzip, json, sys, collections, glob
f = sorted(glob.glob(sys.argv[1] + '/*rank0*.json.gz'))[-1]
ev = json.load(gzip.open(f, 'rt'))['traceEvents']
# map correlation id: cpu_op (aten::mm etc.) -> kernel name/dur via 'ac2g' flow is complex; use cuda_runtime launch corr ids
corr_kernel = {}
for e in ev:
    if e.get('ph') == 'X' and e.get('cat') == 'kernel':
        c = e.get('args', {}).get('correlation')
        if c is not None: corr_kernel[c] = (e['name'][:40], e.get('dur', 0))
launch = [e for e in ev if e.get('ph') == 'X' and e.get('cat') == 'cuda_runtime']
ops = [e for e in ev if e.get('ph') == 'X' and e.get('cat') == 'cpu_op']
ops.sort(key=lambda e: e['ts'])
import bisect
starts = [o['ts'] for o in ops]
agg = collections.Counter(); cnt = collections.Counter()
for l in launch:
    c = l.get('args', {}).get('correlation'); k = corr_kernel.get(c)
    if not k: continue
    if not (k[0].startswith('Cijk') or k[0].startswith('ncclDev')): continue
    # innermost cpu_op containing the launch
    i = bisect.bisect_right(starts, l['ts']) - 1; best = None
    while i >= 0 and i > len(ops) - 10**7:
        o = ops[i]
        if o['ts'] <= l['ts'] <= o['ts'] + o.get('dur', 0):
            if best is None or o['dur'] < best['dur']: best = o
            if o['name'] not in ('aten::mm', 'aten::matmul', 'aten::linear', 'aten::addmm', 'aten::bmm', 'aten::_scaled_mm'): pass
        if l['ts'] - o['ts'] > 5e5: break
        i -= 1
    key = (k[0][:24], best['name'][:40] if best else '?', str(best.get('args', {}).get('Input Dims', ''))[:90] if best else '')
    agg[key] += k[1]; cnt[key] += 1
for key, us in agg.most_common(20):
    print('%8.1f ms x%-5d %s | %s | %s' % (us / 1e3, cnt[key], *key))
