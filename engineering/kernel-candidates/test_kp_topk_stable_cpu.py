"""CPU test of kp_topk_stable.canonicalize_: tie-heavy rows, both seq_lens layouts; result = gt-set + lowest tied columns."""
import sys, torch
sys.path.insert(0, '/opt/deepseek-v41/kernels')
import kp_topk_stable as ts
g = torch.Generator().manual_seed(3)
ok = True
for trial in range(200):
    rows, cols, k = 8, int(torch.randint(40, 300, (1,), generator=g)), int(torch.randint(4, 32, (1,), generator=g))
    lg = torch.randint(0, 6, (rows, cols), generator=g).float()  # many ties
    next_n = 4
    seq = torch.randint(1, cols + 4, (rows // next_n,), generator=g).to(torch.int32)
    ends = [(min(cols, max(0, int(seq[r // next_n]) - next_n + r % next_n + 1))) for r in range(rows)]
    idx = torch.full((rows, k), -1, dtype=torch.int32)
    for r in range(rows):  # a 'native' result with arbitrary tie choice: random permutation then stable sort by score
        e = ends[r]
        if e == 0:
            continue
        perm = torch.randperm(e, generator=g)
        order = perm[torch.argsort(-lg[r, perm], stable=True)][:k]
        idx[r, :len(order)] = order.to(torch.int32)
    ts.canonicalize_(lg, next_n, seq, idx, rows, k)
    for r in range(rows):
        e = ends[r]
        if e <= k:
            continue
        sc = lg[r, :e]
        want = sorted(sorted(range(e), key=lambda c: (-float(sc[c]), c))[:k])
        got = sorted(idx[r].tolist())
        if got != want or idx[r].tolist() != sorted(idx[r].tolist()):
            ok = False
print('topk stable cpu', 'ok' if ok else 'FAIL')
