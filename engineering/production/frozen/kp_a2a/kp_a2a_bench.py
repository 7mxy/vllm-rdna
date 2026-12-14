"""4-process bench of kp_a2a (host-shm all-to-all). Correctness: rank r output chunk j == peer j input chunk r
(bitwise). Plus eager latency and a captured-graph safety+correctness check. Writes $ARM_OUT/kp-a2a-bench.json.
Self-orchestrating (spawns 4 ranks); needs the 4 GPUs free (C2 stopped)."""
import ctypes, json, mmap, os, subprocess, sys, threading, time
RUNTIME = '/opt/deepseek-v41/splitk/runtime'
LIB = '/opt/deepseek-v41/model-storage/kp_a2a_build/a1/kp_a2a_a1.so'
SIZES = (('fp32_16', 16, 'float32'), ('bf16_16', 16, 'bfloat16'), ('fp32_512', 512, 'float32'),
         ('bf16_2048', 2048, 'bfloat16'))
SLOT = 24 << 20  # max payload bf16_2048 = 16 MiB; 24 MiB slot is ample, keeps the pinned segment small
BASE_ENV = dict(NCCL_P2P_DISABLE='1', NCCL_PROTO='Simple', NCCL_DEBUG='WARN', NCCL_ALGO='Ring',
                GLOO_SOCKET_IFNAME='lo')  # all 4 ranks are local; force loopback rendezvous
WORLD = 4


def worker():
    rank = int(os.environ['RANK']); out_dir = os.environ['KP_RUN_DIR']
    try: sys.stdout.reconfigure(line_buffering=True); sys.stderr.reconfigure(line_buffering=True)
    except Exception: pass
    def log(m): print('[r%d] %s' % (rank, m), flush=True)
    sys.path.insert(0, RUNTIME); os.chdir(RUNTIME)
    import torch, torch.distributed as dist
    torch.cuda.set_device(rank); dev = torch.device('cuda', rank)
    torch.ops.load_library(LIB); log('lib loaded')
    res = dict(rank=rank, sizes={}); state = dict(open=None)

    def save():
        json.dump(res, open(os.path.join(out_dir, 'rank%d.json' % rank), 'w'))

    def watchdog():
        while True:
            if state['open'] is not None and time.time() - state['open'] > 45:
                res['stall'] = state.get('where'); save(); os._exit(86)
            time.sleep(0.5)
    threading.Thread(target=watchdog, daemon=True).start()
    dist.init_process_group(backend='gloo', init_method='file://' + os.path.join(out_dir, 'store'), world_size=WORLD, rank=rank)
    path = '/dev/shm/kp-a2a-bench-%d' % os.getppid()
    size = 4096 + 2 * WORLD * SLOT
    if rank == 0:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600); os.ftruncate(fd, size)
    dist.barrier()
    if rank != 0:
        fd = os.open(path, os.O_RDWR)
    mm = mmap.mmap(fd, size); os.close(fd); state['mm'] = mm
    log('mmap ok size=%d' % size)
    addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
    seg = torch.ops.kp_a2a.register_host(addr, size); log('register_host ok')
    seq = torch.zeros(1, dtype=torch.int64, device=dev); err = torch.zeros(1, dtype=torch.int32, device=dev)
    dist.barrier(); log('setup barrier passed')
    budget = 20 * 100_000_000

    def data(r, it, rows, dtype):
        g = torch.Generator(device=dev); g.manual_seed(1000003 * r + 7919 * it + rows)
        return (torch.randn((rows, 4096), generator=g, device=dev) * (1 + r)).to(dtype).reshape(-1)

    def expected(it, rows, dtype):
        # out on this rank: chunk j = data(rank=j)[this rank's chunk]. chunk size = total/WORLD.
        n = rows * 4096; c = n // WORLD
        out = torch.empty(n, dtype=dtype, device=dev)
        for j in range(WORLD):
            out[j * c:(j + 1) * c] = data(j, it, rows, dtype)[rank * c:(rank + 1) * c]
        return out

    def a2a(x):
        return torch.ops.kp_a2a.all_to_all(x, seg, SLOT, rank, seq, err, budget, 72)
    it = 0
    for label, rows, dname in SIZES:
        dtype = getattr(torch, dname)
        view = torch.int16 if dtype == torch.bfloat16 else torch.int32
        row = {}; exact = True
        dist.barrier()
        for k in range(12):
            it += 1; state['open'] = time.time(); state['where'] = label + ':check'
            y = a2a(data(rank, it, rows, dtype)); torch.cuda.synchronize()
            exact = exact and bool(torch.equal(y.view(view), expected(it, rows, dtype).view(view)))
        state['open'] = None; row['exact'] = exact; row['err'] = int(err.item())
        x = data(rank, it, rows, dtype); dist.barrier()
        lat = []
        for k in range(30):
            state['open'] = time.time(); state['where'] = label + ':lat'
            t = time.perf_counter(); a2a(x); torch.cuda.synchronize(); lat.append((time.perf_counter() - t) * 1e3)
        lat.sort(); row['lat_ms_median'] = round(lat[15], 4); row['lat_ms_min'] = round(lat[0], 4); state['open'] = None
        # graph-capture safety + correctness: 20 captured calls, replay twice, check last bitwise
        dist.barrier()
        try:
            inputs = [torch.empty_like(x) for _ in range(20)]
            stream = torch.cuda.Stream(); stream.wait_stream(torch.cuda.current_stream())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(stream):
                a2a(inputs[0]); torch.cuda.synchronize()
            state['open'] = time.time(); state['where'] = label + ':graph-capture'
            with torch.cuda.graph(graph):
                outs = [a2a(inputs[k]) for k in range(20)]
            gexact = True
            for rep in range(2):
                its = []
                for k in range(len(outs)):
                    it += 1; its.append(it); inputs[k].copy_(data(rank, it, rows, dtype))
                torch.cuda.synchronize(); dist.barrier()
                t = time.perf_counter(); graph.replay(); torch.cuda.synchronize()
                row['graph_ms_per_call'] = round((time.perf_counter() - t) * 1e3 / len(outs), 4)
                for k in (0, len(outs) - 1):
                    gexact = gexact and bool(torch.equal(outs[k].view(view), expected(its[k], rows, dtype).view(view)))
            row['graph_exact'] = gexact; state['open'] = None
        except Exception as exc:
            row['graph_error'] = repr(exc)[:300]
        row['err_after'] = int(err.item())
        res['sizes'][label] = row; save(); print(rank, label, json.dumps(row), flush=True)
    res['ok'] = True; save(); dist.barrier()
    if rank == 0:
        os.unlink(path)
    os._exit(0)


def main():
    out = os.environ.get('ARM_OUT', '.'); run_dir = os.path.join(out, 'a2a'); os.makedirs(run_dir, exist_ok=True)
    env = dict(os.environ, KP_RUN_DIR=run_dir, KP_WORKER='1', **BASE_ENV)
    procs = [subprocess.Popen([sys.executable, '-B', os.path.abspath(__file__)], env=dict(env, RANK=str(r)),
                              stdout=open(os.path.join(run_dir, 'rank%d.log' % r), 'w'), stderr=subprocess.STDOUT) for r in range(WORLD)]
    deadline = time.time() + 300
    while time.time() < deadline and any(p.poll() is None for p in procs):
        time.sleep(0.5)
    for p in procs:
        if p.poll() is None:
            p.kill()
    ranks = []
    for r in range(WORLD):
        try: ranks.append(json.load(open(os.path.join(run_dir, 'rank%d.json' % r))))
        except Exception as exc: ranks.append(dict(rank=r, error=repr(exc)))
    allok = all(r.get('ok') for r in ranks) and all(s.get('exact') and s.get('graph_exact') for rr in ranks for s in rr.get('sizes', {}).values())
    json.dump(dict(exitcodes=[p.returncode for p in procs], all_exact=allok, ranks=ranks),
              open(os.path.join(out, 'kp-a2a-bench.json'), 'w'), indent=1)
    print('KP_A2A all_exact=%s' % allok, flush=True)
    return 0 if allok else 1


if __name__ == '__main__':
    if os.environ.get('KP_WORKER') == '1':
        worker()
    else:
        sys.exit(main())
