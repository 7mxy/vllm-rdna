"""CPU unit test of the piecing/assembly logic against torch.cat, with a simulated 4-rank kp_a2a."""
import itertools, os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'runtime'))
import kp_v41_gather as G

W = 4

def run(shape, dtype, dim, slot):
    g = torch.Generator().manual_seed(hash((shape, str(dtype), dim, slot)) & 0xffff)
    if dtype.is_floating_point:
        ins = [torch.randn(shape, generator=g).to(dtype) for _ in range(W)]
    else:
        ins = [torch.randint(-100, 100, shape, generator=g).to(dtype) for _ in range(W)]
    ref = torch.cat(ins, dim=dim)
    # precompute every rank's piece sequence, then simulate a2a per rank: out chunk j = rank j's chunk r
    flats = [t.contiguous().view(-1).view(torch.uint8) for t in ins]
    pieces = []
    for r in range(W):
        seq = []
        G.flat_gather_pieces(flats[r], W, slot, lambda x, seq=seq: (seq.append(x.clone()), x)[1])
        pieces.append(seq)
    for r in range(W):
        it = iter(range(len(pieces[r])))
        def a2a(x, r=r, it=it):
            k = next(it)
            n = x.numel() // W
            return torch.cat([pieces[j][k][r * n:(r + 1) * n] for j in range(W)])
        out = G.exact_all_gather(ins[r], dim, None, W, r, slot, a2a)
        assert out.shape == ref.shape, (out.shape, ref.shape)
        assert torch.equal(out.contiguous().view(-1).view(torch.uint8), ref.contiguous().view(-1).view(torch.uint8)), (shape, dtype, dim, slot, r)
    return len(pieces[0])

cases = 0; multi = 0
for shape, dim in [((7, 6, 256), 1), ((7, 6, 256), 0), ((5, 3), -1), ((1, 6, 256), 1), ((513, 4, 40), 0),
                   ((3, 5, 7), 2), ((2048, 24), 0), ((0, 4), 0)]:
    for dtype in (torch.bfloat16, torch.float32, torch.int32, torch.uint8, torch.float16):
        for slot in (48 << 20, 4096, 64 * 3):
            if shape[0] == 0:
                continue
            n = run(shape, dtype, dim, slot); cases += 1; multi += n > 1
print('PASS', cases, 'cases;', multi, 'used >1 piece (incl. odd-byte padding)')
