"""Bounded one-GPU BLAS structure probe; repaired fixed-M tail and checkpoints.

Preserves j16ku3's dispatch shapes, including M=12 when K is not divisible by M.
Never changes production arithmetic. Run only inside an exclusive guarded window.
"""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

RUNTIME = '/opt/deepseek-v41/splitk/runtime'


def tail_rows(start, m, k=4096):
    if not 0 <= start < k or m <= 0:
        raise ValueError('invalid probe row range')
    return min(m, k - start)


def main():
    sys.path.insert(0, RUNTIME)
    os.chdir(RUNTIME)
    import torch
    torch.cuda.set_device(0)
    dev = torch.device('cuda', 0)
    big = float(2 ** 27)
    out = {}
    arm = Path(os.environ['ARM_OUT'])
    started = time.monotonic()

    def checkpoint(label):
        torch.cuda.synchronize()
        # Keep partial evidence if a later shape fails; verdict written only last.
        temp = arm / 'kp-mm-probe3.partial.npz'
        np.savez(temp, **out)
        os.replace(temp, arm / 'kp-mm-probe3.npz')
        print('PROBE3', label, 'elapsed_s', round(time.monotonic() - started, 3), flush=True)

    for n, cols in ((512, (0, 64, 127, 128, 129, 191, 192, 255, 256, 384, 511)),
                    (160, (0, 127, 128, 159)), (2048, (0, 128, 1024, 2047)),
                    (1024, (0, 128, 1023))):
        w = torch.ones((n, 4096), dtype=torch.bfloat16, device=dev)
        values = np.zeros((len(cols), 4096), dtype=np.float32)
        for start in range(0, 4096, 4):
            x = torch.ones((4, 4096), dtype=torch.bfloat16)
            for row in range(4):
                x[row, start + row] = big
            result = torch.mm(x.to(dev), w.T, out_dtype=torch.float32)
            values[:, start:start + 4] = result[:, list(cols)].cpu().numpy().T
        out[f'probe_n{n}'] = values
        out[f'cols_n{n}'] = np.array(cols)
        checkpoint(f'N={n}')

    w = torch.ones((64, 4096), dtype=torch.bfloat16, device=dev)
    for m in (1, 8, 12, 16):
        values = np.zeros(4096, dtype=np.float32)
        for start in range(0, 4096, m):
            valid = tail_rows(start, m)
            x = torch.ones((m, 4096), dtype=torch.bfloat16)
            for row in range(valid):
                x[row, start + row] = big
            result = torch.mm(x.to(dev), w.T, out_dtype=torch.float32)
            values[start:start + valid] = result[:valid, 0].cpu().numpy()
        out[f'probe_m{m}'] = values
        checkpoint(f'M={m}')

    generator = torch.Generator().manual_seed(9)
    for n in (64, 160, 512, 1024, 2048):
        w = (torch.randn((n, 4096), generator=generator) * 0.05).to(torch.bfloat16).to(dev)
        out[f'w_n{n}'] = w.float().cpu().numpy()
        for m in (1, 4, 8, 12, 16):
            x = torch.randn((m, 4096), generator=generator).to(torch.bfloat16).to(dev)
            first = torch.mm(x, w.T, out_dtype=torch.float32)
            equal = all(torch.equal(first.view(torch.int32), torch.mm(x, w.T, out_dtype=torch.float32).view(torch.int32))
                        for _ in range(3))
            if not equal:
                raise RuntimeError(f'BLAS bitwise repeatability failed M={m} N={n}')
            tag = f'm{m}_n{n}'
            out[f'x_{tag}'] = x.float().cpu().numpy()
            out[f'ref_{tag}'] = first.cpu().numpy()
        checkpoint(f'random N={n}')
    (arm / 'verdict.json').write_text(json.dumps(dict(
        p2p_gather=True, _run_id=os.environ.get('DSV4_RUN_ID'),
        _revision=os.environ.get('DSV4_EXPERIMENT_REVISION'))))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
