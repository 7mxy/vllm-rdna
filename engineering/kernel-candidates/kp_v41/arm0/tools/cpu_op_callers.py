"""Attribute CPU op time (e.g. aten::item, aten::repeat_interleave) to the innermost enclosing python frames. Usage: <prof_dir> <op> [depth]"""
import gzip, json, sys, collections, glob, bisect
f = sorted(glob.glob(sys.argv[1] + '/*rank0*.json.gz'))[-1]; op = sys.argv[2]; depth = int(sys.argv[3]) if len(sys.argv) > 3 else 3
ev = json.load(gzip.open(f, 'rt'))['traceEvents']
py = collections.defaultdict(list)
for e in ev:
    if e.get('ph') == 'X' and e.get('cat') == 'python_function':
        py[e['tid']].append(e)
agg = collections.Counter(); cnt = collections.Counter()
for e in ev:
    if e.get('ph') == 'X' and e.get('name') == op and e.get('cat') == 'cpu_op':
        t0, t1 = e['ts'], e['ts'] + e.get('dur', 0)
        encl = [p for p in py.get(e['tid'], []) if p['ts'] <= t0 and p['ts'] + p.get('dur', 0) >= t1]
        encl.sort(key=lambda p: p.get('dur', 0))
        key = ' < '.join(p['name'][-60:] for p in encl[:depth])
        agg[key] += e.get('dur', 0) / 1000; cnt[key] += 1
for k, v in agg.most_common(12):
    print(f'{v:9.1f} ms x{cnt[k]:<5} {k}')
