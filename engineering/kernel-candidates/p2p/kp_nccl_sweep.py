"""RCCL SHM transport tuning sweep for the all-reduce sizes the model uses (P2P stays OFF). No model, light duty.

Prefill spends ~40% of each step in all-reduces (43 x 32 MiB int32 wo_b + 43 x 16 MiB packed int32), decode does ~130 small
ones per step (256 KiB int32). Cost model so far: ~3.2 ms fixed + ~0.16 ms/MiB, with the production env
(NCCL_PROTO=Simple, default algorithm / buffer size / channel count). This sweeps env-only knobs:
NCCL_ALGO, NCCL_BUFFSIZE, NCCL_MIN_NCHANNELS/NCCL_MAX_NCHANNELS, NCCL_PROTO (small messages only matter for LL).

For each config: 4 processes (one per V620), vLLM PyNcclCommunicator on a gloo group, exactly as the model does it.
Every reduce is int32 with rank-disjoint slots (the canonical encoding), so the expected result is known and the
check is bitwise. Reports median/min ms per size and whether every result was exact.
Writes $ARM_OUT/kp-nccl-sweep.json and verdict.json.
"""
import json
import os
import subprocess
import sys
import threading
import time

RUNTIME = '/opt/deepseek-v41/splitk/runtime'
SIZES = (('decode_256KiB', 4 * 4, 4096), ('packed_16MiB', 2 * 510, 4096), ('wo_b_32MiB', 4 * 510, 4096))
BASE_ENV = dict(NCCL_P2P_DISABLE='1', NCCL_P2P_LEVEL='pxb', NCCL_PROTO='Simple', RCCL_P2P_BATCH_ENABLE='1',
                RCCL_P2P_NET_DISABLE='1', RCCL_MSCCL_ENABLE='0', NCCL_DEBUG='WARN')
CONFIGS = [
    ('prod', {}),
    ('algo_ring', dict(NCCL_ALGO='Ring')),
    ('algo_tree', dict(NCCL_ALGO='Tree')),
    ('buff_16M', dict(NCCL_BUFFSIZE=str(16 << 20))),
    ('buff_64M', dict(NCCL_BUFFSIZE=str(64 << 20))),
    ('chan_4', dict(NCCL_MIN_NCHANNELS='4', NCCL_MAX_NCHANNELS='4')),
    ('chan_8', dict(NCCL_MIN_NCHANNELS='8', NCCL_MAX_NCHANNELS='8')),
    ('ring_buff_64M', dict(NCCL_ALGO='Ring', NCCL_BUFFSIZE=str(64 << 20))),
    ('chan_4_buff_64M', dict(NCCL_MIN_NCHANNELS='4', NCCL_MAX_NCHANNELS='4', NCCL_BUFFSIZE=str(64 << 20))),
    ('proto_unset', dict(NCCL_PROTO='__unset__')),
    ('proto_LL', dict(NCCL_PROTO='LL')),
    ('msccl_on', dict(RCCL_MSCCL_ENABLE='1')),
]


def worker():
    rank = int(os.environ['RANK'])
    out_dir = os.environ['KP_RUN_DIR']
    iters = int(os.environ.get('KP_ITERS', '25'))
    sys.path.insert(0, RUNTIME)
    os.chdir(RUNTIME)
    import torch
    import torch.distributed as dist
    torch.cuda.set_device(rank)
    device = torch.device('cuda', rank)
    result = dict(rank=rank, sizes={})
    state = dict(open=None)

    def save():
        with open(os.path.join(out_dir, 'rank%d.json' % rank), 'w') as stream:
            json.dump(result, stream)

    def watchdog():
        while True:
            opened = state['open']
            if opened is not None and time.time() - opened > 40:
                result['stall'] = True
                save()
                os._exit(86)
            time.sleep(1)

    threading.Thread(target=watchdog, daemon=True).start()
    dist.init_process_group(backend='gloo', init_method='file://' + os.path.join(out_dir, 'store'), world_size=4, rank=rank)
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
    comm = PyNcclCommunicator(group=dist.group.WORLD, device=device)
    for label, rows4, cols in SIZES:
        rows = rows4 // 4 if label != 'packed_16MiB' else rows4 // 2
        # rank-disjoint slots: this rank writes (rank + 1) * pattern into its own quarter (or its own 16-bit half pair)
        encoded = torch.zeros((rows4, cols), dtype=torch.int32, device=device)
        pattern = (torch.arange(cols, device=device, dtype=torch.int32) * 2654435 + 12345) & 0x7FFF
        if label == 'packed_16MiB':
            half = encoded.view(torch.int16).view(2, rows, cols, 2)
            half[rank // 2, :, :, rank % 2] = ((pattern + rank) & 0x7FFF).to(torch.int16)
            expected = torch.zeros((rows4, cols), dtype=torch.int32, device=device)
            exp_half = expected.view(torch.int16).view(2, rows, cols, 2)
            for r in range(4):
                exp_half[r // 2, :, :, r % 2] = ((pattern + r) & 0x7FFF).to(torch.int16)
        else:
            encoded[rank * rows:(rank + 1) * rows] = pattern + rank
            expected = torch.cat([(pattern + r).expand(rows, cols) for r in range(4)])
        times, exact = [], True
        dist.barrier()
        for i in range(iters + 3):
            state['open'] = time.time()
            started = time.perf_counter()
            output = comm.all_reduce(encoded)
            torch.cuda.synchronize(device)
            elapsed = (time.perf_counter() - started) * 1e3
            state['open'] = None
            if i >= 3:
                times.append(elapsed)
            if i in (0, iters + 2):
                exact = exact and bool(torch.equal(output, expected))
            time.sleep(0.01)
        times.sort()
        result['sizes'][label] = dict(ms_median=round(times[len(times) // 2], 3), ms_min=round(times[0], 3),
                                      ms_p90=round(times[int(len(times) * 0.9)], 3), exact=exact,
                                      mib=round(encoded.numel() * 4 / 2**20, 2))
        save()
        del encoded, expected, output
    result['ok'] = True
    save()
    dist.barrier()
    os._exit(0)


def main():
    out = os.environ.get('ARM_OUT', '.')
    summary = {}
    for name, extra in CONFIGS:
        run_dir = os.path.join(out, 'sweep-' + name)
        os.makedirs(run_dir, exist_ok=True)
        env = dict(os.environ, KP_RUN_DIR=run_dir, KP_WORKER='1', **BASE_ENV)
        for key, value in extra.items():
            if value == '__unset__':
                env.pop(key, None)
            else:
                env[key] = value
        procs = []
        for rank in range(4):
            log = open(os.path.join(run_dir, 'rank%d.log' % rank), 'w')
            procs.append(subprocess.Popen([sys.executable, '-B', os.path.abspath(__file__)], env=dict(env, RANK=str(rank)),
                                          stdout=log, stderr=subprocess.STDOUT))
        deadline = time.time() + 75
        while time.time() < deadline and any(p.poll() is None for p in procs):
            time.sleep(0.5)
        for p in procs:
            if p.poll() is None:
                p.kill()
        ranks = []
        for rank in range(4):
            try:
                with open(os.path.join(run_dir, 'rank%d.json' % rank)) as stream:
                    ranks.append(json.load(stream))
            except Exception as exc:
                ranks.append(dict(rank=rank, error=repr(exc)))
        row = dict(env=extra, exitcodes=[p.returncode for p in procs], complete=all(r.get('ok') for r in ranks))
        for label, _, _ in SIZES:
            cells = [r['sizes'][label] for r in ranks if label in r.get('sizes', {})]
            if cells:
                row[label] = dict(ms_median=max(c['ms_median'] for c in cells), ms_min=min(c['ms_min'] for c in cells),
                                  exact=all(c['exact'] for c in cells), ranks=len(cells))
        summary[name] = row
        with open(os.path.join(out, 'kp-nccl-sweep.json'), 'w') as stream:
            json.dump(summary, stream, indent=1)
        print(name, json.dumps({k: v for k, v in row.items() if k != 'env'}), flush=True)
        time.sleep(2)
    ok = summary.get('prod', {}).get('complete', False)
    with open(os.path.join(out, 'verdict.json'), 'w') as stream:
        json.dump(dict(p2p_gather=ok, _run_id=os.environ.get('DSV4_RUN_ID'), _revision=os.environ.get('DSV4_EXPERIMENT_REVISION')), stream)
    return 0


if __name__ == '__main__':
    if os.environ.get('KP_WORKER') == '1':
        worker()
    else:
        sys.exit(main())
