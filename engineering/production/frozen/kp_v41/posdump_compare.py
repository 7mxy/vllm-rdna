"""Compare saved activation hashes by absolute position (A = reference)."""
import argparse, collections, glob, json, os, sys
import torch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('reference')
parser.add_argument('candidate')
parser.add_argument('seq', nargs='?', type=int, default=0)
parser.add_argument('--v41-superchunk-config', help='Model config for comparing initialized V4.1 rows across slice boundaries')
args = parser.parse_args()

compress_ratios = None
if args.v41_superchunk_config:
    with open(args.v41_superchunk_config) as config:
        model_config = json.load(config)
    compress_ratios = model_config.get('text_config', model_config)['compress_ratios']
    print('Comparing only group-boundary rows for compressor and indexer K, and assembled mHC outputs')


def load(d):
    m = collections.defaultdict(dict)          # layer -> key -> {pos: hash}
    order = {}
    for f in sorted(glob.glob(os.path.join(d, 's%02d-st*-L*.pt' % args.seq))):
        r = torch.load(f)
        L = r['layer']; pos = r['pos'].tolist()
        order.setdefault(L, r['order'])
        for k, h in r['h'].items():
            dd = m[L].setdefault(k, {})
            dd.update(zip(pos, h.tolist()))
    return m, order


ma, oa = load(args.reference)
mb, _ = load(args.candidate)
print('layers A %d B %d' % (len(ma), len(mb)))
first = None
incomplete = not ma or not mb
for L in sorted(ma):
    if L not in mb:
        print('L%02d missing in B' % L)
        incomplete = True
        continue
    rep = []
    for k in oa[L]:
        module = k.split('#', 1)[0]
        if compress_ratios is not None and module == 'mhc_pre_delayed._post':
            # The hook sees each inner slice, which doesn't span the outer step.
            # mhc_pre_delayed exposes the assembled post residual.
            continue
        a, b = ma[L].get(k, {}), mb[L].get(k)
        if b is None:
            print('L%02d %s: missing in B' % (L, k))
            incomplete = True
            continue
        common = sorted(set(a) & set(b))
        if compress_ratios is not None and module in ('attn.compressor', 'attn.indexer.wk'):
            ratio = compress_ratios[L]
            if ratio > 1:
                common = [p for p in common if (p + 1) % ratio == 0]
        if module == 'OUT' and len(common) != len(a):
            print('L%02d %s: B covers %d/%d reference positions' % (L, k, len(common), len(a)))
            incomplete = True
        if not common:
            print('L%02d %s: no shared positions' % (L, k))
            incomplete = True
            continue
        bad = [p for p in common if a[p] != b[p]]
        if bad:
            rep.append('%s: %d/%d positions differ (first %d)' % (k, len(bad), len(common), bad[0]))
    if rep:
        print('L%02d first diff: %s' % (L, rep[0]))
        for r in rep[1:6]:
            print('      %s' % r)
        if first is None:
            first = (L, rep[0])
print('FIRST', first if first is not None else ('incomplete comparison' if incomplete else None))
sys.exit(7 if first is not None else 2 if incomplete else 0)
