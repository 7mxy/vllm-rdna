"""Summarise a rocprofv3 kernel trace directory (one *_kernel_trace.csv per rank process).
Usage: analyze_rocprof.py <dir> [--split]   (--split: first/second half of each rank's window separately = c1 / c2 load)
Per rank and phase: wall window, GPU busy (union), idle, kernel count, idle-gap histogram (launch overhead), top kernels by
time and count, and the most frequent kernel 'bigrams' (adjacent pairs = fusion candidates)."""
import csv, collections, glob, os, re, sys

d = sys.argv[1]; split = '--split' in sys.argv


def short(n):
    n = re.sub(r'\(.*', '', n)
    n = re.sub(r'void |at::native::|<.*', '', n)
    return n[:70]


def summarise(rows, label):
    rows.sort(key=lambda r: r[0])
    t0, t1 = rows[0][0], max(r[1] for r in rows)
    busy, cur_s, cur_e = 0, rows[0][0], rows[0][1]
    gaps = []
    for s, e, n in rows[1:]:
        if s > cur_e:
            busy += cur_e - cur_s; gaps.append(s - cur_e); cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    busy += cur_e - cur_s
    win = t1 - t0
    tm, ct = collections.Counter(), collections.Counter()
    for s, e, n in rows:
        tm[n] += e - s; ct[n] += 1
    big = collections.Counter((rows[i][2], rows[i + 1][2]) for i in range(len(rows) - 1))
    h = collections.Counter()
    for g in gaps:
        h['<5us' if g < 5e3 else '5-20us' if g < 2e4 else '20-100us' if g < 1e5 else '0.1-1ms' if g < 1e6 else '>1ms'] += g
    print('== %s: window %.1f ms, busy %.1f ms (%.0f%%), idle %.1f ms, %d kernels (%.1f/ms)' % (
        label, win / 1e6, busy / 1e6, 100 * busy / win, (win - busy) / 1e6, len(rows), len(rows) / (win / 1e6)))
    wait = sum(t for n, t in tm.items() if 'k3_sum' in n)
    print('   gred k3_sum (cross-rank wait + sum) %.1f ms -> own compute ~%.1f ms; MoE router calls (topkGating) %d' % (
        wait / 1e6, (busy - wait) / 1e6, sum(c for n, c in ct.items() if 'topkGating' in n)))
    print('   idle by gap size: ' + ', '.join('%s %.1f ms (n=%d)' % (k, h[k] / 1e6, sum(1 for g in gaps if (
        '<5us' if g < 5e3 else '5-20us' if g < 2e4 else '20-100us' if g < 1e5 else '0.1-1ms' if g < 1e6 else '>1ms') == k))
        for k in ('<5us', '5-20us', '20-100us', '0.1-1ms', '>1ms')))
    print('   top by time:')
    for n, t in tm.most_common(22):
        print('   %8.1f ms %5.1f%% x%-7d avg %6.1f us  %s' % (t / 1e6, 100 * t / busy, ct[n], t / ct[n] / 1e3, n))
    print('   top by count (small kernels = launch-overhead / fusion candidates):')
    for n, c in ct.most_common(15):
        print('   x%-7d %8.1f ms avg %6.1f us  %s' % (c, tm[n] / 1e6, tm[n] / c / 1e3, n))
    print('   top adjacent pairs:')
    for (a, b), c in big.most_common(12):
        print('   x%-7d %s -> %s' % (c, a, b))


for f in sorted(glob.glob(os.path.join(d, '**', '*kernel_trace.csv'), recursive=True)):
    rows = []
    with open(f) as fh:
        for r in csv.DictReader(fh):
            rows.append((int(r['Start_Timestamp']), int(r['End_Timestamp']), short(r['Kernel_Name'])))
    if len(rows) < 100:
        continue
    lab = os.path.basename(f).split('_')[0]
    if split:
        rows.sort(key=lambda r: r[0]); mid = (rows[0][0] + rows[-1][1]) // 2
        summarise([r for r in rows if r[0] < mid], lab + ' first half (c1)')
        summarise([r for r in rows if r[0] >= mid], lab + ' second half (c2)')
    else:
        summarise(rows, lab)
