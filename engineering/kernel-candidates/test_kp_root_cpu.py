"""CPU contract: root ordered sum == canonical ordered_sum bitwise (BF16 and FP32), incl. signed zeros/inf/cancellation."""
import sys, torch
sys.path.insert(0, '/opt/deepseek-v41/kernels'); sys.path.insert(0, '/opt/deepseek-v41/splitk')
import kp_root_reduce as k
import canonical_moe_reduce as c
g = torch.Generator().manual_seed(3)
for dtype, view in ((torch.bfloat16, torch.int16), (torch.float32, torch.int32)):
    for trial in range(20):
        parts = [(torch.randn(70, 64, generator=g) * 10 ** float(torch.randint(-6, 6, (1,), generator=g))).to(dtype) for _ in range(4)]
        parts[1][0, :4] = -0.0; parts[0][0, :4] = -0.0; parts[2][0, :4] = -0.0; parts[3][0, :4] = -0.0
        parts[2][1] = -parts[0][1]; parts[3][2, 0] = float('inf')
        want = c.ordered_sum(torch.cat(parts), 70, 4)
        got = k.ordered_root_sum(parts[0], torch.stack(parts[1:]))
        assert torch.equal(want.view(view), got.view(view))
print('PASS root ordered sum == canonical ordered_sum (bitwise, 40 trials)')
