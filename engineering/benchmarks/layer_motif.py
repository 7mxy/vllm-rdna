"""Print the kernel sequence (name, grid, wg, dur us, gap-before us) between two consecutive MoE-router kernels on one rank,
for a steady decode layer, plus the most common per-layer sequence length. Usage: layer_motif.py <kernel_trace.csv> [layer_index]"""
import csv, collections, re, sys
f = sys.argv[1]; pick = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
rows = []
for r in csv.DictReader(open(f)):
    n = re.sub(r'\(.*', '', r['Kernel_Name']); n = re.sub(r'void |at::native::', '', n)
    rows.append((int(r['Start_Timestamp']), int(r['End_Timestamp']), n[:90], r['Grid_Size_X'], r['Workgroup_Size_X']))
rows.sort()
idx = [i for i, r in enumerate(rows) if 'topkGating' in r[2]]
lens = collections.Counter(idx[k + 1] - idx[k] for k in range(len(idx) - 1))
print('router calls', len(idx), 'per-layer kernel count (top):', lens.most_common(6))
common = lens.most_common(1)[0][0]
cands = [k for k in range(len(idx) - 1) if idx[k + 1] - idx[k] == common]
k = cands[min(pick, len(cands) - 1)]
seq = rows[idx[k]:idx[k + 1]]
print('layer at router #%d, %d kernels, span %.1f us' % (k, len(seq), (seq[-1][1] - seq[0][0]) / 1e3))
prev = None
for s, e, n, gx, wx in seq:
    print('%7.1f %7.1f  grid %-8s wg %-4s %s' % ((s - prev) / 1e3 if prev else 0, (e - s) / 1e3, gx, wx, n)); prev = e
