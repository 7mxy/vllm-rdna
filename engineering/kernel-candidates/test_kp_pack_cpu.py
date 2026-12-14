"""CPU contract: packed encode -> exact int32 rank sum -> decode == canonical ordered_sum, bitwise."""
import sys, torch
sys.path.insert(0, '/opt/deepseek-v41/kernels'); sys.path.insert(0, '/opt/deepseek-v41/splitk')
import kp_pack_reduce as k
import canonical_moe_reduce as c
g = torch.Generator().manual_seed(5)
import itertools
for trial in range(30):
    rows, cols = 70 + trial, 64
    parts = [(torch.randn(rows, cols, generator=g) * 10 ** float(torch.randint(-6, 6, (1,), generator=g))).to(torch.bfloat16) for _ in range(4)]
    for p in parts: p[0, :4] = -0.0
    parts[2][1] = -parts[0][1]; parts[3][2, 0] = float('inf');
    enc = [k.encode(p, r) for r, p in enumerate(parts)]
    for order in ((0, 1, 2, 3), (3, 1, 0, 2), (2, 3, 1, 0)):   # RCCL ring order must not matter
        raw = torch.zeros_like(enc[0])
        for r in order: raw = raw + enc[r]
        got = k.decode(raw, rows, cols)
        want = c.ordered_sum(torch.cat(parts), rows, 4)
        assert torch.equal(want.view(torch.int16), got.view(torch.int16))
# NaN rows excluded: CPU strided vs contiguous add_ may pick a different NaN payload; NaN activations are out of contract.
print('PASS packed reduce == canonical ordered_sum (bitwise, 30 trials x 3 ring orders)')
