"""Replay a kp_v41_memprof snapshot trace to the allocation peak; group live blocks by call site.
usage: memprof_report.py rankN.pickle [--top 25] [--depth 2]"""
import argparse, collections, pickle, os


def site(frames, depth):
    keep = []
    for f in frames or []:
        fn = f.get('filename', '')
        if ('kp_v41' in fn or '/vllm/' in fn or 'deepseek' in fn) and 'torch/' not in fn:
            keep.append('%s:%d %s' % (os.path.basename(fn), f.get('line', 0), f.get('name', '')))
        if len(keep) >= depth:
            break
    return ' <- '.join(keep) or '(no kp/vllm frame)'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('pickle'); ap.add_argument('--top', type=int, default=25); ap.add_argument('--depth', type=int, default=2)
    a = ap.parse_args()
    snap = pickle.load(open(a.pickle, 'rb'))
    dev = max(range(len(snap['device_traces'])), key=lambda i: len(snap['device_traces'][i]))
    tr = snap['device_traces'][dev]
    live, cur, peak, peak_live = {}, 0, 0, None
    for e in tr:
        act = e['action']
        if act == 'alloc':
            live[e['addr']] = (e['size'], e.get('frames'))
            cur += e['size']
            if cur > peak:
                peak, peak_live = cur, dict(live)
        elif act in ('free_completed',):
            b = live.pop(e['addr'], None)
            if b:
                cur -= b[0]
    g = collections.Counter(); n = collections.Counter()
    for size, frames in (peak_live or {}).values():
        k = site(frames, a.depth); g[k] += size; n[k] += 1
    print('trace events %d, peak of traced allocations %.3f GiB (relative to start of recording)' % (len(tr), peak / 2**30))
    for k, v in g.most_common(a.top):
        print('%8.1f MiB  x%-5d %s' % (v / 2**20, n[k], k))


if __name__ == '__main__':
    main()
