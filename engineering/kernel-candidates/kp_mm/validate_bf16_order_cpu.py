"""Validate on the random dumps: one fp32 accumulator per output, K visited ascending and circular from
start = 128 * ((n // 32) % 32), then round-to-nearest-even to BF16. Compare bitwise with the GPU F.linear output."""
import sys
import numpy as np
import torch
A = sys.argv[1]
d = np.load(A + '/kp-lmhead-order.npz', mmap_mode='r')
K, N = 4096, 32320
W = torch.from_numpy(np.array(d['W'])).view(torch.bfloat16).float()
start = torch.tensor(128 * ((np.arange(N) // 32) % 32))
cols = torch.arange(N)
for tag in ('m1_t0', 'm1_t1', 'm4_t0', 'm4_t1', 'm8_t0', 'm8_t1'):
    x = torch.from_numpy(np.array(d['x_' + tag])).view(torch.bfloat16).float()
    lin = torch.from_numpy(np.array(d['lin_' + tag]))
    acc = torch.zeros((x.shape[0], N), dtype=torch.float32)
    for step in range(K):
        k = (start + step) % K
        acc += x[:, k] * W[cols, k]
    pred = acc.to(torch.bfloat16).view(torch.int16)
    print(tag, 'mismatches', int((pred != lin).sum()), 'of', lin.numel(), flush=True)
