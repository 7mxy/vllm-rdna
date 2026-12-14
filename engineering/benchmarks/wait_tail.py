"""Cross-rank wait-tail analysis of a rocprofv3 kernel trace dir (4 ranks). Usage: wait_tail.py <trace_dir> [first|second]
Prints per rank steady own compute / k3 wait (excluding >5 ms stalls), k3 wait percentiles, and for tail reduces
(skew > 200 us) what the last-arriving rank did extra vs the earliest: experts (moe_gemv_h5*), other kernels, idle."""
import csv, bisect, collections, glob, os, sys
D = sys.argv[1]; half = sys.argv[2] if len(sys.argv) > 2 else 'first'
files = sorted(glob.glob(os.path.join(D, '**', '*_kernel_trace.csv'), recursive=True))
K = {}
for f in files:
    rs = [(int(r['Start_Timestamp']), int(r['End_Timestamp']), r['Kernel_Name']) for r in csv.DictReader(open(f, newline=''))]
    if len(rs) > 1000:
        K[os.path.basename(f).split('_')[0]] = sorted(rs)
P = sorted(K)
t0 = max(K[p][0][0] for p in P); t1 = min(max(e for s, e, n in K[p]) for p in P); mid = (t0 + t1) // 2
lo, hi = (t0, mid) if half == 'first' else (mid, t1)
print('ranks', P, 'window %.1f s, half %s' % ((t1 - t0) / 1e9, half))
for p in P:
    own = k3 = st = 0.0; w = []
    for s, e, n in K[p]:
        if not lo <= s < hi: continue
        d = (e - s) / 1e3
        if d > 5000: st += d; continue
        if 'k3_sum' in n: k3 += d; w.append(d)
        else: own += d
    w.sort(); m = len(w)
    print('%s own %.0f ms  k3 wait %.0f ms (%.0f%%)  stalls>5ms %.0f ms  k3 p50 %.0f p90 %.0f us  h5b-calls %d' % (
        p, own / 1e3, k3 / 1e3, 100 * k3 / max(1, own + k3), st / 1e3, w[m // 2] if m else 0, w[9 * m // 10] if m else 0,
        sum(1 for s, e, n in K[p] if lo <= s < hi and 'h5b' in n)))
k3 = {p: [(s, e) for s, e, n in K[p] if 'k3_sum' in n and lo <= s < hi] for p in P}
ends = {p: [e for s, e in k3[p]] for p in P}
agg = collections.Counter(); ref = k3[P[0]]
for i in range(1, len(ref)):
    e0 = ref[i][1]; m = {}
    for p in P:
        j = bisect.bisect_left(ends[p], e0 - 200000)
        if j < len(ends[p]) and abs(ends[p][j] - e0) < 200000: m[p] = j
    if len(m) < len(P): continue
    starts = {p: k3[p][m[p]][0] for p in P}
    lag = max(P, key=lambda p: starts[p]); early = min(P, key=lambda p: starts[p])
    sk = (starts[lag] - starts[early]) / 1e3
    agg['all'] += 1
    if sk < 200: continue
    if m[lag] == 0 or m[early] == 0: continue
    def split(p):
        a, b = k3[p][m[p] - 1][1], starts[p]
        ks = K[p][bisect.bisect_left(K[p], (a, 0, '')):bisect.bisect_left(K[p], (b, 0, ''))]
        h = sum(e - s for s, e, n in ks if 'moe_gemv_h5' in n); o = sum(e - s for s, e, n in ks if 'moe_gemv_h5' not in n)
        return h, o, (b - a) - h - o
    hl, ol, il = split(lag); he, oe, ie = split(early)
    agg['n'] += 1; agg['skew'] += sk; agg['h'] += (hl - he) / 1e3; agg['o'] += (ol - oe) / 1e3; agg['i'] += (il - ie) / 1e3
n = max(1, agg['n'])
print('reduces matched %d, tail (skew>200us) %d (%.0f%%), mean tail skew %.0f us' % (agg['all'], agg['n'], 100 * agg['n'] / max(1, agg['all']), agg['skew'] / n))
print('laggard extra per tail reduce: experts %+.0f us, other kernels %+.0f us, idle/host %+.0f us' % (agg['h'] / n, agg['o'] / n, agg['i'] / n))
