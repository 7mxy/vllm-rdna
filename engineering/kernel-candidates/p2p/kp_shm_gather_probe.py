"""P2 shm-gather feasibility: per-rank D2H 8 MiB + H2D 24 MiB + host barrier, 4 GPUs.

Measures, per rank (4 processes, one per V620):
  A) floor: D2H 8 MiB -> H2D 24 MiB + one host barrier, no CPU staging copy
  B) realistic: D2H 8 MiB -> memcpy into a /dev/shm segment -> barrier -> memcpy 24 MiB out -> H2D 24 MiB
Target from the P2 design: total < 4 ms (current RCCL 32 MiB all-reduce is ~8.5 ms).

Writes $ARM_OUT/rank<N>.json and $ARM_OUT/verdict.json (with "p2p_gather": true for the harness).
"""
import json
import mmap
import os
import statistics
import subprocess
import sys
import time

import numpy as np
import torch
import torch.distributed as dist

N8 = 8 * 1024 * 1024 // 4  # float32 elements in 8 MiB
N24 = 24 * 1024 * 1024 // 4
ITERS = 20


def worker():
    rank = int(os.environ['RANK'])
    out = os.environ['KP_RUN_DIR']
    torch.cuda.set_device(rank)
    dev = torch.device('cuda', rank)
    dist.init_process_group('gloo', init_method='file://' + os.path.join(out, 'store'), world_size=4, rank=rank)

    g8 = torch.ones(N8, dtype=torch.float32, device=dev)
    h8 = torch.empty(N8, dtype=torch.float32, pin_memory=True)
    g24 = torch.empty(N24, dtype=torch.float32, device=dev)
    h24 = torch.ones(N24, dtype=torch.float32, pin_memory=True)
    h24n = h24.numpy()

    # shared staging segment, created by main() before spawn
    with open(os.path.join(out, 'shm.bin'), 'r+b') as f:
        mm = mmap.mmap(f.fileno(), 4 * 8 * 1024 * 1024)
    mv = memoryview(mm)

    for _ in range(3):
        h8.copy_(g8, non_blocking=True)
        g24.copy_(h24, non_blocking=True)
        torch.cuda.synchronize(dev)
    dist.barrier()

    def run_floor():
        dist.barrier()
        t0 = time.perf_counter()
        h8.copy_(g8, non_blocking=True)
        torch.cuda.synchronize(dev)
        t1 = time.perf_counter()
        g24.copy_(h24, non_blocking=True)
        torch.cuda.synchronize(dev)
        t2 = time.perf_counter()
        dist.barrier()
        t3 = time.perf_counter()
        return [(t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3]

    def run_real():
        dist.barrier()
        t0 = time.perf_counter()
        h8.copy_(g8, non_blocking=True)
        torch.cuda.synchronize(dev)
        mv[rank * 8 * 1024 * 1024:(rank + 1) * 8 * 1024 * 1024] = h8.numpy().tobytes()
        t1 = time.perf_counter()
        dist.barrier()
        t2 = time.perf_counter()
        for j in range(4):
            if j == rank:
                continue
            part = np.frombuffer(mv, dtype=np.float32, count=N8, offset=j * 8 * 1024 * 1024)
            h24n[(j if j < rank else j - 1) * N8:(j if j < rank else j - 1) * N8 + N8] = part
        t3 = time.perf_counter()
        g24.copy_(h24, non_blocking=True)
        torch.cuda.synchronize(dev)
        t4 = time.perf_counter()
        return [(t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3, (t4 - t3) * 1e3]

    floor = [run_floor() for _ in range(ITERS)]
    real = [run_real() for _ in range(ITERS)]
    fl = [statistics.median(r[i] for r in floor) for i in range(3)]
    rl = [statistics.median(r[i] for r in real) for i in range(4)]
    res = dict(
        rank=rank,
        floor_d2h8_ms=round(fl[0], 3), floor_h2d24_ms=round(fl[1], 3), floor_barrier_ms=round(fl[2], 3),
        floor_total_ms=round(sum(fl), 3),
        real_d2h8_ms=round(rl[0], 3), real_shm_write_ms=round(rl[1], 3), real_barrier_ms=round(rl[2], 3),
        real_shm_read_ms=round(rl[3], 3),
        real_total_ms=round(rl[0] + rl[1] + rl[2] + rl[3], 3),
    )
    json.dump(res, open(os.path.join(out, 'rank%d.json' % rank), 'w'), indent=1)
    dist.barrier()
    os._exit(0)


def main():
    out = os.environ.get('ARM_OUT', '.')
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'shm.bin'), 'wb') as f:
        f.truncate(4 * 8 * 1024 * 1024)
    procs = []
    for r in range(4):
        log = open(os.path.join(out, 'rank%d.log' % r), 'w')
        procs.append(subprocess.Popen([sys.executable, '-B', os.path.abspath(__file__)],
                                      env=dict(os.environ, RANK=str(r), KP_RUN_DIR=out, KP_WORKER='1'),
                                      stdout=log, stderr=subprocess.STDOUT))
    for p in procs:
        p.wait(timeout=300)
    ranks = []
    for r in range(4):
        try:
            ranks.append(json.load(open(os.path.join(out, 'rank%d.json' % r))))
        except Exception as exc:
            ranks.append(dict(rank=r, error=repr(exc)))
    ok = all('error' not in r for r in ranks)
    json.dump(dict(ranks=ranks, ok=ok, p2p_gather=True), open(os.path.join(out, 'verdict.json'), 'w'), indent=1)
    for r in ranks:
        print('rank', r.get('rank'),
              'floor_total', r.get('floor_total_ms'),
              'real_total', r.get('real_total_ms'),
              '(d2h8 %s + shm_w %s + barrier %s + shm_r %s)' % (
                  r.get('real_d2h8_ms'), r.get('real_shm_write_ms'), r.get('real_barrier_ms'), r.get('real_shm_read_ms')),
              r.get('error', ''))
    return 0 if ok else 1


if __name__ == '__main__':
    if os.environ.get('KP_WORKER') == '1':
        worker()
    else:
        sys.exit(main())
