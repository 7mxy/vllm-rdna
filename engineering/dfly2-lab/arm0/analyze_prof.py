"""Summarize torch-profiler chrome traces: GPU kernel time by name (top N) + totals. Usage: analyze_prof.py <dir> [rank_glob]"""
import gzip, json, glob, os, sys, collections
d = sys.argv[1]; pat = sys.argv[2] if len(sys.argv) > 2 else '*rank0*'
fs = sorted(glob.glob(os.path.join(d, pat + '.json*'))) or sorted(glob.glob(os.path.join(d, '*.json*')))
f = fs[-1]; print('trace', f)
op = gzip.open if f.endswith('.gz') else open
ev = json.load(op(f, 'rt'))
ev = ev['traceEvents'] if isinstance(ev, dict) else ev
k = collections.Counter(); n = collections.Counter(); cpu = collections.Counter()
tmin, tmax = 1e30, 0
for e in ev:
    if e.get('ph') != 'X':
        continue
    c = e.get('cat', '')
    if c in ('kernel', 'gpu_memcpy', 'gpu_memset'):
        k[e['name'][:110]] += e.get('dur', 0); n[e['name'][:110]] += 1
        tmin = min(tmin, e['ts']); tmax = max(tmax, e['ts'] + e.get('dur', 0))
    elif c == 'cpu_op':
        cpu[e['name'][:80]] += e.get('dur', 0)
tot = sum(k.values())
print('GPU busy %.1f ms over window %.1f ms (%d kernels)' % (tot / 1e3, (tmax - tmin) / 1e3, sum(n.values())))
for name, us in k.most_common(25):
    print('%8.1f ms %5.1f%% x%-6d %s' % (us / 1e3, 100 * us / max(tot, 1), n[name], name))
print('--- top CPU ops')
for name, us in cpu.most_common(12):
    print('%8.1f ms %s' % (us / 1e3, name))
