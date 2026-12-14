"""Async vs sync shared-memory reduce, 4 ranks, no model, light duty. Bitwise against the canonical RCCL reduce.
Each rank issues bursts of B back-to-back reduces with NO host sync in between (as in a prefill step), alternating FP32
[510,4096] and BF16 [510,4096] with fresh data, then checks every result. Times one burst per mode.
Writes $ARM_OUT/kp-shm-async-bench.json and verdict.json."""
import json, os, subprocess, sys, threading, time

KP = '/opt/deepseek-v41/kernels'
RUNTIME = '/opt/deepseek-v41/splitk/runtime'
BURST = 86


def worker():
    rank = int(os.environ['RANK']); out_dir = os.environ['KP_RUN_DIR']; asynchronous = os.environ['KP_ASYNC'] == '1'
    sys.path.insert(0, KP); sys.path.insert(0, RUNTIME); os.chdir(RUNTIME)
    import torch
    import torch.distributed as dist
    import kp_shm_reduce as shm
    torch.cuda.set_device(rank); device = torch.device('cuda', rank)
    result = dict(rank=rank, asynchronous=asynchronous); state = dict(t=None)

    def save():
        json.dump(result, open(os.path.join(out_dir, 'rank%d.json' % rank), 'w'))

    def watchdog():
        while True:
            if state['t'] is not None and time.time() - state['t'] > 60:
                result['stall'] = True; save(); os._exit(86)
            time.sleep(1)

    threading.Thread(target=watchdog, daemon=True).start()
    dist.init_process_group(backend='gloo', init_method='file://' + os.path.join(out_dir, 'store'), world_size=4, rank=rank)
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
    comm = PyNcclCommunicator(group=dist.group.WORLD, device=device)
    ex = shm.Exchange(os.environ['KP_SHM_PATH'], rank, 20 << 20, create=(rank == 0), asynchronous=asynchronous)
    result['registered'], result['async_active'] = ex.registered, ex.asynchronous

    def canonical(value):
        rows = value.shape[0]
        enc = torch.zeros((4 * rows, value.shape[1]), dtype=torch.int32, device=device)
        bits = value.view(torch.int16).to(torch.int32) if value.dtype == torch.bfloat16 else value.view(torch.int32)
        enc[rank * rows:(rank + 1) * rows].copy_(bits)
        raw = comm.all_reduce(enc)
        gathered = raw.to(torch.int16).view(torch.bfloat16) if value.dtype == torch.bfloat16 else raw.view(torch.float32)
        out = gathered[:rows].clone()
        for o in range(1, 4):
            out.add_(gathered[o * rows:(o + 1) * rows])
        return out

    equal = total = 0; times = []
    for burst in range(4):
        values = []
        for i in range(BURST):
            g = torch.Generator().manual_seed(7919 * rank + 1000 * burst + i)
            dtype = torch.float32 if i % 2 == 0 else torch.bfloat16
            values.append((torch.randn((510, 4096), generator=g) * (0.01, 1.0, 300.0)[i % 3]).to(dtype).to(device))
        torch.cuda.synchronize(device); dist.barrier()
        state['t'] = time.time(); started = time.perf_counter()
        outs = [ex.reduce(v) for v in values]
        torch.cuda.synchronize(device)
        times.append((time.perf_counter() - started) * 1e3); state['t'] = None
        for v, o in zip(values, outs):
            ref = canonical(v); view = torch.int16 if v.dtype == torch.bfloat16 else torch.int32
            total += 1; equal += int(torch.equal(ref.view(view), o.view(view)))
        torch.cuda.synchronize(device)
    ex.publish() if ex.asynchronous else None
    result.update(checks=total, bitwise_equal=equal, burst_ms=[round(t, 1) for t in times],
                  per_call_ms=round(sorted(times)[len(times) // 2] / BURST, 3), wait_ms=round(shm._state['wait_ms'], 1), ok=True)
    save(); dist.barrier(); os._exit(0)


def main():
    out = os.environ.get('ARM_OUT', '.'); summary = {}
    for name, flag in (('sync', '0'), ('async', '1'), ('sync_again', '0'), ('async_again', '1')):
        run_dir = os.path.join(out, name); os.makedirs(run_dir, exist_ok=True)
        path = '/dev/shm/dsv4-kp-shm-asyncbench-%d-%s' % (os.getpid(), name)
        env = dict(os.environ, KP_RUN_DIR=run_dir, KP_WORKER='1', KP_SHM_PATH=path, KP_ASYNC=flag, NCCL_P2P_DISABLE='1',
                   NCCL_P2P_LEVEL='pxb', NCCL_PROTO='Simple', NCCL_ALGO='Ring', RCCL_P2P_BATCH_ENABLE='1',
                   RCCL_P2P_NET_DISABLE='1', RCCL_MSCCL_ENABLE='0', NCCL_DEBUG='WARN')
        procs = [subprocess.Popen([sys.executable, '-B', os.path.abspath(__file__)], env=dict(env, RANK=str(r)),
                                  stdout=open(os.path.join(run_dir, 'rank%d.log' % r), 'w'), stderr=subprocess.STDOUT) for r in range(4)]
        deadline = time.time() + 200
        while time.time() < deadline and any(p.poll() is None for p in procs):
            time.sleep(0.5)
        for p in procs:
            if p.poll() is None:
                p.kill()
        try:
            os.unlink(path)
        except OSError:
            pass
        ranks = []
        for r in range(4):
            try:
                ranks.append(json.load(open(os.path.join(run_dir, 'rank%d.json' % r))))
            except Exception as exc:
                ranks.append(dict(rank=r, error=repr(exc)))
        summary[name] = dict(exitcodes=[p.returncode for p in procs], ranks=ranks)
        json.dump(summary, open(os.path.join(out, 'kp-shm-async-bench.json'), 'w'), indent=1)
        for r in ranks:
            print(name, 'rank', r.get('rank'), 'async', r.get('async_active'), 'equal %s/%s' % (r.get('bitwise_equal'), r.get('checks')),
                  'per_call_ms', r.get('per_call_ms'), 'bursts', r.get('burst_ms'), r.get('error', ''), 'STALL' if r.get('stall') else '', flush=True)
        time.sleep(2)
    ok = all(r.get('ok') and r['bitwise_equal'] == r['checks'] for v in summary.values() for r in v['ranks'])
    json.dump(dict(p2p_gather=True, shm_async_bitwise=ok, _run_id=os.environ.get('DSV4_RUN_ID'),
                   _revision=os.environ.get('DSV4_EXPERIMENT_REVISION')), open(os.path.join(out, 'verdict.json'), 'w'))
    print('SHM_ASYNC_BITWISE', ok, flush=True)
    return 0


if __name__ == '__main__':
    if os.environ.get('KP_WORKER') == '1':
        worker()
    else:
        sys.exit(main())
