"""Bounded P2P gather microbench: can a rank read another rank's GPU buffer directly (torch CUDA IPC + peer copy)?

4 processes, one per V620. Each shares one staging tensor on its own device with the other three via torch CUDA IPC.
Per iteration every rank writes a fresh pattern, a host barrier, then each rank copies the 3 peer stagings to its own
device and checks them bit-for-bit. Light duty only: ITER iterations per size with a pause between them.
Writes $ARM_OUT/kp-p2p-bench.json and verdict.json. No model, no RCCL.
"""
import json
import os
import sys
import time


def pattern(rank, iteration, shape, dtype):
    import torch
    g = torch.Generator().manual_seed(1000 * rank + iteration)
    return torch.randn(shape, generator=g).to(dtype)


def worker(rank, world, sizes, iters, pause, inbox, outboxes, barrier, results):
    import torch
    out = dict(rank=rank, sizes={})
    try:
        device = torch.device('cuda', rank)
        out['peer_access'] = [bool(torch.cuda.can_device_access_peer(rank, p)) for p in range(world)]
        for label, shape, dtype in sizes:
            dtype = getattr(torch, dtype)
            staging = torch.zeros(shape, dtype=dtype, device=device)
            for peer in range(world):
                if peer != rank:
                    outboxes[peer].put((rank, staging))
            remote = {}
            for _ in range(world - 1):
                source, tensor = inbox.get(timeout=120)
                remote[source] = tensor
            out.setdefault('remote_devices', {})[label] = {s: str(t.device) for s, t in remote.items()}
            gathered = torch.empty((world,) + tuple(shape), dtype=dtype, device=device)
            view = torch.int16 if dtype == torch.bfloat16 else torch.int32
            times, equal, total = [], 0, 0
            for iteration in range(iters):
                staging.copy_(pattern(rank, iteration, shape, dtype))
                torch.cuda.synchronize(device)
                barrier.wait(timeout=120)
                started = time.perf_counter()
                for source, tensor in remote.items():
                    gathered[source].copy_(tensor)
                torch.cuda.synchronize(device)
                times.append((time.perf_counter() - started) * 1e3)
                for source in remote:
                    want = pattern(source, iteration, shape, dtype).view(view)
                    total += 1
                    equal += int(torch.equal(gathered[source].cpu().view(view), want))
                barrier.wait(timeout=120)
                time.sleep(pause)
            nbytes = staging.numel() * staging.element_size()
            steady = sorted(times[2:])
            out['sizes'][label] = dict(bytes=nbytes, iters=iters, bitwise_equal=equal, checks=total,
                                       ms_median=steady[len(steady) // 2], ms_min=steady[0], ms_max=steady[-1],
                                       gib_per_s=3 * nbytes / 2**30 / (steady[len(steady) // 2] / 1e3))
            del remote, staging, gathered
            barrier.wait(timeout=120)
        out['ok'] = True
    except Exception as exc:
        import traceback
        out['ok'] = False
        out['error'] = repr(exc)
        out['trace'] = traceback.format_exc()[-1500:]
        try:
            barrier.abort()
        except Exception:
            pass
    results.put(out)


def main():
    import torch
    import torch.multiprocessing as mp
    world = 4
    iters = int(os.environ.get('KP_P2P_ITERS', '30'))
    pause = float(os.environ.get('KP_P2P_PAUSE', '0.05'))
    sizes = [('bf16_4MiB', (512, 4096), 'bfloat16'), ('fp32_8MiB', (512, 4096), 'float32')]
    ctx = mp.get_context('spawn')
    inboxes = [ctx.Queue() for _ in range(world)]
    barrier = ctx.Barrier(world)
    results = ctx.Queue()
    procs = [ctx.Process(target=worker, args=(r, world, sizes, iters, pause, inboxes[r], inboxes, barrier, results))
             for r in range(world)]
    for p in procs:
        p.start()
    rows = []
    deadline = time.time() + 400
    while len(rows) < world and time.time() < deadline:
        try:
            rows.append(results.get(timeout=5))
        except Exception:
            if not any(p.is_alive() for p in procs):
                break
    for p in procs:
        p.join(timeout=20)
        if p.is_alive():
            p.kill()
    rows.sort(key=lambda r: r['rank'])
    ok = len(rows) == world and all(r.get('ok') and all(s['bitwise_equal'] == s['checks'] for s in r['sizes'].values())
                                     for r in rows)
    out = os.environ.get('ARM_OUT', '.')
    with open(os.path.join(out, 'kp-p2p-bench.json'), 'w') as stream:
        json.dump(dict(ok=ok, ranks=rows, exitcodes=[p.exitcode for p in procs]), stream, indent=1)
    with open(os.path.join(out, 'verdict.json'), 'w') as stream:
        json.dump(dict(p2p_gather=ok, _run_id=os.environ.get('DSV4_RUN_ID'), _revision=os.environ.get('DSV4_EXPERIMENT_REVISION')), stream)
    print(json.dumps(dict(ok=ok, summary=[{k: (round(v['ms_median'], 3), round(v['gib_per_s'], 1), v['bitwise_equal'], v['checks'])
                                           for k, v in r.get('sizes', {}).items()} or r.get('error') for r in rows])))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
