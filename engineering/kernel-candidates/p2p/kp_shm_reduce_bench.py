"""Bitwise + timing test of kp_shm_reduce.Exchange against the canonical RCCL reduce. 4 ranks, no model, light duty.

For FP32 [510, 4096] (wo_b) and BF16 [510, 4096] (MoE): every iteration each rank makes fresh seeded data, reduces it
with (a) the canonical rank-stacked int32 RCCL all-reduce + ordered add (what production does) and (b) the shared-memory
exchange, compares the two results bit for bit, and times both (synchronised). Sub-runs: host-registered segment and
plain pageable segment. Writes $ARM_OUT/kp-shm-reduce-bench.json and verdict.json.
"""
import json, os, subprocess, sys, threading, time

KP = '/opt/deepseek-v41/kernels'
RUNTIME = '/opt/deepseek-v41/splitk/runtime'
CASES = (('wo_b_fp32', 'float32', 510, 4096), ('moe_bf16', 'bfloat16', 510, 4096), ('rows_128_fp32', 'float32', 128, 4096))


def worker():
    rank = int(os.environ['RANK']); out_dir = os.environ['KP_RUN_DIR']; iters = int(os.environ.get('KP_ITERS', '30'))
    sys.path.insert(0, KP); sys.path.insert(0, RUNTIME); os.chdir(RUNTIME)
    import torch
    import torch.distributed as dist
    import kp_shm_reduce as shm
    torch.cuda.set_device(rank); device = torch.device('cuda', rank)
    result = dict(rank=rank, cases={}); state = dict(open=None)

    def save():
        json.dump(result, open(os.path.join(out_dir, 'rank%d.json' % rank), 'w'))

    def watchdog():
        while True:
            if state['open'] is not None and time.time() - state['open'] > 45:
                result['stall'] = True; save(); os._exit(86)
            time.sleep(1)

    threading.Thread(target=watchdog, daemon=True).start()
    dist.init_process_group(backend='gloo', init_method='file://' + os.path.join(out_dir, 'store'), world_size=4, rank=rank)
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
    comm = PyNcclCommunicator(group=dist.group.WORLD, device=device)
    exchange = shm.Exchange(os.environ['KP_SHM_PATH'], rank, 20 << 20, create=(rank == 0))
    result['registered'] = exchange.registered

    def canonical(value):
        rows = value.shape[0]
        encoded = torch.zeros((4 * rows, value.shape[1]), dtype=torch.int32, device=device)
        bits = value.view(torch.int16).to(torch.int32) if value.dtype == torch.bfloat16 else value.view(torch.int32)
        encoded[rank * rows:(rank + 1) * rows].copy_(bits)
        raw = comm.all_reduce(encoded)
        gathered = raw.to(torch.int16).view(torch.bfloat16) if value.dtype == torch.bfloat16 else raw.view(torch.float32)
        output = gathered[:rows].clone()
        for other in range(1, 4):
            output.add_(gathered[other * rows:(other + 1) * rows])
        return output

    for label, dtype, rows, cols in CASES:
        dtype = getattr(torch, dtype)
        view = torch.int16 if dtype == torch.bfloat16 else torch.int32
        t_can, t_shm, equal, total = [], [], 0, 0
        dist.barrier()
        for i in range(iters + 3):
            g = torch.Generator().manual_seed(100003 * rank + i)
            scale = (0.01, 1.0, 300.0)[i % 3]
            value = (torch.randn((rows, cols), generator=g) * scale).to(dtype).to(device)
            torch.cuda.synchronize(device)
            state['open'] = time.time()
            started = time.perf_counter(); reference = canonical(value); torch.cuda.synchronize(device)
            mid = time.perf_counter(); output = exchange.reduce(value); torch.cuda.synchronize(device)
            end = time.perf_counter(); state['open'] = None
            total += 1
            equal += int(torch.equal(reference.view(view), output.view(view)))
            if i >= 3:
                t_can.append((mid - started) * 1e3); t_shm.append((end - mid) * 1e3)
        t_can.sort(); t_shm.sort()
        result['cases'][label] = dict(checks=total, bitwise_equal=equal, canonical_ms=round(t_can[len(t_can) // 2], 3),
                                      shm_ms=round(t_shm[len(t_shm) // 2], 3), shm_ms_p90=round(t_shm[int(len(t_shm) * 0.9)], 3),
                                      nonzero=int(torch.count_nonzero(output).item()))
        save()
    result['wait_ms_total'] = round(shm._state['wait_ms'], 1)
    result['ok'] = True; save()
    dist.barrier(); os._exit(0)


def main():
    out = os.environ.get('ARM_OUT', '.'); summary = {}
    modes = (('registered', '1', '0'), ('rs1', '1', '1'), ('rs2', '1', '2')) if os.environ.get('KP_SHM_RS_MODES') else \
        (('registered', '1', '0'), ('pageable', '0', '0'))
    for name, register, rs in modes:
        run_dir = os.path.join(out, 'shm-' + name); os.makedirs(run_dir, exist_ok=True)
        path = '/dev/shm/dsv4-kp-shm-bench-%d-%s' % (os.getpid(), name)
        env = dict(os.environ, KP_RUN_DIR=run_dir, KP_WORKER='1', KP_SHM_PATH=path, DSV4_KP_SHM_REGISTER=register, DSV4_KP_SHM_RS=rs,
                   NCCL_P2P_DISABLE='1', NCCL_P2P_LEVEL='pxb', NCCL_PROTO='Simple', RCCL_P2P_BATCH_ENABLE='1',
                   RCCL_P2P_NET_DISABLE='1', RCCL_MSCCL_ENABLE='0', NCCL_DEBUG='WARN')
        procs = [subprocess.Popen([sys.executable, '-B', os.path.abspath(__file__)], env=dict(env, RANK=str(r)),
                                  stdout=open(os.path.join(run_dir, 'rank%d.log' % r), 'w'), stderr=subprocess.STDOUT) for r in range(4)]
        deadline = time.time() + 150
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
        json.dump(summary, open(os.path.join(out, 'kp-shm-reduce-bench.json'), 'w'), indent=1)
        for r in ranks:
            print(name, 'rank', r.get('rank'), 'registered', r.get('registered'), json.dumps(r.get('cases')), r.get('error', ''), flush=True)
        time.sleep(2)
    ok = all(r.get('ok') and all(c['bitwise_equal'] == c['checks'] for c in r['cases'].values())
             for v in summary.values() for r in v['ranks'])
    json.dump(dict(p2p_gather=True, shm_reduce_bitwise=ok, _run_id=os.environ.get('DSV4_RUN_ID'),
                   _revision=os.environ.get('DSV4_EXPERIMENT_REVISION')), open(os.path.join(out, 'verdict.json'), 'w'))
    print('SHM_REDUCE_BITWISE', ok, flush=True)
    return 0


if __name__ == '__main__':
    if os.environ.get('KP_WORKER') == '1':
        worker()
    else:
        sys.exit(main())
