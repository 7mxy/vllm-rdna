"""4-process bench of kp_gred (GPU-only rank-ordered reduce through a shared host-registered segment). Light duty.
Per size/dtype: bitwise check against the canonical torch sum (clone r0, add_ r1, r2, r3) on fresh seeded data every call,
eager latency (sync per call), back-to-back throughput, a captured CUDA graph of 20 calls (graph safety + bits), and the
RCCL rank-stacked int32 all-reduce (current canonical transport) for the same payload. Writes $ARM_OUT/kp-gred-bench.json."""
import ctypes, json, mmap, os, subprocess, sys, threading, time
RUNTIME = '/opt/deepseek-v41/splitk/runtime'
LIB = '/opt/deepseek-v41/kernels/kp_gred/build/g2/kp_gred_g2.so'
SIZES = (('fp32_4', 4, 'float32'), ('fp32_16', 16, 'float32'), ('bf16_16', 16, 'bfloat16'), ('fp32_504', 504, 'float32'),
         ('bf16_504', 504, 'bfloat16'))
SLOT = 9 << 20
BASE_ENV = dict(NCCL_P2P_DISABLE='1', NCCL_P2P_LEVEL='pxb', NCCL_PROTO='Simple', RCCL_P2P_BATCH_ENABLE='1',
                RCCL_P2P_NET_DISABLE='1', RCCL_MSCCL_ENABLE='0', NCCL_DEBUG='WARN', NCCL_ALGO='Ring')


def worker():
    rank = int(os.environ['RANK']); out_dir = os.environ['KP_RUN_DIR']
    sys.path.insert(0, RUNTIME); os.chdir(RUNTIME)
    import torch, torch.distributed as dist
    torch.cuda.set_device(rank); dev = torch.device('cuda', rank)
    torch.ops.load_library(LIB)
    res = dict(rank=rank, sizes={})
    state = dict(open=None)

    def save():
        json.dump(res, open(os.path.join(out_dir, 'rank%d.json' % rank), 'w'))

    def watchdog():
        while True:
            if state['open'] is not None and time.time() - state['open'] > 45:
                res['stall'] = state.get('where')
                try:
                    import numpy as np
                    c = np.frombuffer(state['mm'], dtype=np.int64, count=512); res['counters'] = dict(ready=c[0:32:8].tolist(), done=c[128:160:8].tolist())
                except Exception as exc:
                    res['counters'] = repr(exc)
                save(); os._exit(86)
            time.sleep(0.5)
    threading.Thread(target=watchdog, daemon=True).start()
    dist.init_process_group(backend='gloo', init_method='file://' + os.path.join(out_dir, 'store'), world_size=4, rank=rank)
    path = '/dev/shm/kp-gred-bench-%d' % os.getppid()
    size = 4096 + 2 * 4 * SLOT
    if rank == 0:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600); os.ftruncate(fd, size)
    dist.barrier()
    if rank != 0:
        fd = os.open(path, os.O_RDWR)
    mm = mmap.mmap(fd, size); os.close(fd)
    state['mm'] = mm
    addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
    seg = torch.ops.kp_gred.register_host(addr, size)
    seq = torch.zeros(1, dtype=torch.int64, device=dev); err = torch.zeros(1, dtype=torch.int32, device=dev)
    dist.barrier()
    budget = 20 * 100_000_000  # 20 s of the 100 MHz wall clock
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
    comm = PyNcclCommunicator(group=dist.group.WORLD, device=dev)

    def data(r, it, rows, dtype):
        g = torch.Generator(device=dev); g.manual_seed(1000003 * r + 7919 * it + rows)
        return (torch.randn((rows, 4096), generator=g, device=dev) * (1 + r)).to(dtype)

    def canonical(it, rows, dtype):
        out = data(0, it, rows, dtype).clone()
        for r in range(1, 4):
            out.add_(data(r, it, rows, dtype))
        return out

    def red(x):
        return torch.ops.kp_gred.reduce(x, seg, SLOT, rank, seq, err, budget, 72)
    it = 0
    for label, rows, dname in SIZES:
        dtype = getattr(torch, dname)
        view = torch.int16 if dtype == torch.bfloat16 else torch.int32
        row = {}
        exact = True
        dist.barrier()
        for k in range(12):
            it += 1
            state['open'] = time.time(); state['where'] = label + ':check'
            x = data(rank, it, rows, dtype)
            y = red(x); torch.cuda.synchronize()
            exact = exact and bool(torch.equal(y.view(view), canonical(it, rows, dtype).view(view)))
        state['open'] = None
        row['exact'] = exact; row['err'] = int(err.item())
        x = data(rank, it, rows, dtype)
        dist.barrier()
        lat = []
        for k in range(30):
            state['open'] = time.time(); state['where'] = label + ':lat'
            t = time.perf_counter(); red(x); torch.cuda.synchronize(); lat.append((time.perf_counter() - t) * 1e3)
        lat.sort(); row['lat_ms_median'] = round(lat[15], 4); row['lat_ms_min'] = round(lat[0], 4)
        state['open'] = None
        res['sizes'][label] = row; save(); print(rank, label, 'pre-graph', json.dumps(row), flush=True)
        dist.barrier()
        state['open'] = time.time(); state['where'] = label + ':b2b'
        t = time.perf_counter()
        for k in range(50):
            red(x)
        torch.cuda.synchronize(); row['b2b_ms_per_call'] = round((time.perf_counter() - t) * 1e3 / 50, 4)
        # graph: 20 captured calls over 20 distinct inputs; replay twice, check the last output bitwise each time
        dist.barrier()
        state['open'] = time.time(); state['where'] = label + ':graph-warm'
        inputs = [torch.empty_like(x) for _ in range(20)]
        stream = torch.cuda.Stream(); stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.stream(stream):
                red(inputs[0]); torch.cuda.synchronize()  # warm (keeps all ranks in step: every rank does it)
            state['open'] = time.time(); state['where'] = label + ':graph-capture'
            with torch.cuda.graph(graph):
                outs = [red(inputs[k]) for k in range(int(os.environ.get('KP_GRED_GRAPH_CALLS', '20')))]
            # capture did not run kernels; replay must keep ranks in step
            graph_exact = True
            for rep in range(2):
                its = []
                for k in range(len(outs)):
                    it += 1; its.append(it); inputs[k].copy_(data(rank, it, rows, dtype))
                torch.cuda.synchronize(); dist.barrier()
                state['open'] = time.time(); state['where'] = label + ':graph-replay%d' % rep
                t = time.perf_counter(); graph.replay(); torch.cuda.synchronize()
                row['graph_ms_per_call'] = round((time.perf_counter() - t) * 1e3 / len(outs), 4)
                state['open'] = None
                for k in (0, len(outs) - 1):
                    graph_exact = graph_exact and bool(torch.equal(outs[k].view(view), canonical(its[k], rows, dtype).view(view)))
            row['graph_exact'] = graph_exact
            state['open'] = None
        except Exception as exc:
            row['graph_error'] = repr(exc)[:300]
        row['err_after'] = int(err.item())
        # RCCL canonical transport: rank-stacked int32 buffer of 4 x payload
        stacked = torch.zeros((4,) + tuple(x.view(torch.int32).view(-1).shape), dtype=torch.int32, device=dev)
        dist.barrier()
        lat = []
        for k in range(20):
            t = time.perf_counter(); comm.all_reduce(stacked); torch.cuda.synchronize(); lat.append((time.perf_counter() - t) * 1e3)
        lat.sort(); row['rccl_stacked_ms_median'] = round(lat[10], 4)
        res['sizes'][label] = row; save()
        print(rank, label, json.dumps(row), flush=True)
    res['ok'] = True; save(); dist.barrier()
    if rank == 0:
        os.unlink(path)
    os._exit(0)


def main():
    out = os.environ.get('ARM_OUT', '.')
    run_dir = os.path.join(out, 'gred'); os.makedirs(run_dir, exist_ok=True)
    env = dict(os.environ, KP_RUN_DIR=run_dir, KP_WORKER='1', **BASE_ENV)
    procs = [subprocess.Popen([sys.executable, '-B', os.path.abspath(__file__)], env=dict(env, RANK=str(r)),
                              stdout=open(os.path.join(run_dir, 'rank%d.log' % r), 'w'), stderr=subprocess.STDOUT) for r in range(4)]
    deadline = time.time() + 300
    while time.time() < deadline and any(p.poll() is None for p in procs):
        time.sleep(0.5)
    for p in procs:
        if p.poll() is None:
            p.kill()
    ranks = []
    for r in range(4):
        try:
            ranks.append(json.load(open(os.path.join(run_dir, 'rank%d.json' % r))))
        except Exception as exc:
            ranks.append(dict(rank=r, error=repr(exc)))
    summary = dict(exitcodes=[p.returncode for p in procs], ranks=ranks)
    json.dump(summary, open(os.path.join(out, 'kp-gred-bench.json'), 'w'), indent=1)
    json.dump(dict(p2p_gather=all(r.get('ok') for r in ranks), _run_id=os.environ.get('DSV4_RUN_ID'),
                   _revision=os.environ.get('DSV4_EXPERIMENT_REVISION')), open(os.path.join(out, 'verdict.json'), 'w'))
    return 0


if __name__ == '__main__':
    if os.environ.get('KP_WORKER') == '1':
        worker()
    else:
        sys.exit(main())
