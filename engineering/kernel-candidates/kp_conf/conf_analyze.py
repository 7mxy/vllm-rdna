"""Analyse a confidence-calibration run. Usage: conf_analyze.py RUN_DIR
Reads kp-conf-diag-pid*.jsonl (one worker is enough; all ranks log the same) + [PHASE tokens=N] lines of window-serve.log."""
import glob, json, re, statistics, sys, random
run = sys.argv[1]
files = sorted(glob.glob(run + '/kp-conf-diag-pid*.jsonl'))
rows = [json.loads(l) for l in open(files[0])] if files else []
rows = [r for r in rows if r['n'] == 4 and 0 <= r['acc'] <= 3]
print('files', len(files), 'steps(n=4)', len(rows))
if not rows:
    sys.exit()
hist = [sum(1 for r in rows if r['acc'] == a) for a in range(4)]
print('accepted hist', hist, 'mean', round(sum(a * h for a, h in enumerate(hist)) / len(rows), 3))
# calibration per position: P(accepted at k | reached k) by confidence bin
for k in range(3):
    reached = [r for r in rows if r['acc'] >= k]
    print('pos', k, 'reached', len(reached), 'accept', round(sum(r['acc'] > k for r in reached) / max(1, len(reached)), 3))
    for lo, hi in ((0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, .9), (.9, .97), (.97, 1.01)):
        b = [r for r in reached if lo <= r['conf'][k] < hi]
        if b:
            print('   conf [%.2f,%.2f) n=%5d  accept=%.3f  meanconf=%.3f' % (lo, hi, len(b), sum(r['acc'] > k for r in b) / len(b),
                  statistics.mean(r['conf'][k] for r in b)))
# AUC of survival-at-position-k vs "draft k accepted" over ALL steps (what a trim policy needs)
def auc(pos, neg):
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg]); rank = 0.0; i = 0; n = len(allv)
    while i < n:
        j = i
        while j < n and allv[j][0] == allv[i][0]: j += 1
        avg = (i + j + 1) / 2
        rank += avg * sum(1 for t in allv[i:j] if t[1]); i = j
    return (rank - len(pos) * (len(pos) + 1) / 2) / max(1, len(pos) * len(neg))
def surv(r):
    s = []; p = 1.0
    for c in r['conf']: p *= c; s.append(p)
    return s
for k in range(3):
    pos = [surv(r)[k] for r in rows if r['acc'] > k]; neg = [surv(r)[k] for r in rows if r['acc'] <= k]
    print('AUC survival@%d predicts draft %d accepted: %.3f (pos %d neg %d)' % (k, k, auc(pos, neg), len(pos), len(neg)))
# phase timings
ph = {}
for l in open(run + '/window-serve.log', errors='replace'):
    m = re.search(r'\[PHASE tokens=(\d+) n=(\d+)\].*?forward=([\d.]+)ms.*?total=([\d.]+)ms', l)
    if m and 'TP0' in l:
        ph.setdefault(int(m.group(1)), []).append((int(m.group(2)), float(m.group(3)), float(m.group(4))))
cost = {}
for t in sorted(ph):
    if t <= 32:
        w = sum(n for n, _, _ in ph[t]); cost[t] = sum(n * tot for n, _, tot in ph[t]) / w
        print('rows', t, 'steps', w, 'forward %.1f' % (sum(n * f for n, f, _ in ph[t]) / w), 'total %.1f ms' % cost[t])
json.dump(dict(hist=hist, cost=cost), open(run + '/conf-summary.json', 'w'))
# policy simulation
if 4 in cost:
    slope = (cost[16] - cost[4]) / 12 if 16 in cost else (cost[8] - cost[4]) / 4 if 8 in cost else 5.5
    def c_rows(R, sizes=(1, 2, 4, 8, 12, 16)):
        p = min(s for s in sizes if s >= R)
        return cost[p] if p in cost else cost[4] + slope * (p - 4)
    print('cost model: slope %.2f ms/row; R1 %.1f R2 %.1f R4 %.1f R8 %.1f R12 %.1f R16 %.1f' % ((slope,) + tuple(c_rows(x) for x in (1, 2, 4, 8, 12, 16))))
    random.seed(3)
    def sim(c, tau, oracle=False, trials=20000):
        tok = ms = 0.0
        for _ in range(trials):
            R = 0
            for r in random.sample(rows, c):
                if oracle: d = r['acc'] if r['acc'] == 3 else r['acc']  # rows needed = acc+1
                else:
                    s = surv(r); d = 0
                    while d < 3 and s[d] >= tau: d += 1
                tok += min(r['acc'], d) + 1; R += 1 + d
            ms += c_rows(R)
        return 1000 * tok / ms
    for c in (1, 4):
        base = sim(c, -1.0)
        print('c%d baseline %.1f tok/s (model) | oracle %.1f (%+.1f%%)' % (c, base, sim(c, 0, True), 100 * (sim(c, 0, True) / base - 1)))
        for tau in (.2, .3, .4, .5, .6, .7, .8):
            v = sim(c, tau); print('   tau %.1f -> %.1f tok/s (%+.1f%%)' % (tau, v, 100 * (v / base - 1)))
