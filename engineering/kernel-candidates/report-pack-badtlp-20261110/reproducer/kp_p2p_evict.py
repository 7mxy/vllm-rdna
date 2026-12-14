"""KFD queue-eviction microbench: what host activity keeps a rank's GPU queues evicted when RCCL P2P is on?

Finding that motivated it (arm j16kq2): with NCCL_P2P_DISABLE=0 each vLLM worker's KFD queues were evicted ~87%
of wall time from the first collective on (evicted_ms +365 s in 420 s; kernel log names
amdgpu_amdkfd_restore_userptr_worker), so nothing on the GPU makes progress. P2P off: ~1 s total.

4 processes, one per V620, vLLM PyNcclCommunicator on a gloo group (same wrapper the model uses). For each
sub-run (NCCL_P2P_DISABLE=1 then 0) every rank runs the same fixed phase list; every iteration does one host
activity, then one 4 MiB BF16 all-reduce + synchronize, and the phase records the KFD evicted_ms delta, KFD SMI
queue eviction/restore events (with trigger) and all-reduce latency. Light duty: one small reduce per iteration.
Writes $ARM_OUT/kp-p2p-evict.json and verdict.json.
"""
import fcntl
import json
import os
import select
import struct
import subprocess
import sys
import threading
import time

RUNTIME = '/opt/deepseek-v41/splitk/runtime'
TRIGGER = {0: 'svm', 1: 'userptr', 2: 'ttm', 3: 'suspend', 4: 'criu_ckpt', 5: 'criu_restore'}
AMDKFD_IOC_SMI_EVENTS = 0xC0084B1F


def evicted_ms():
    root = '/sys/class/kfd/kfd/proc/%d' % os.getpid()
    out = {}
    try:
        for name in os.listdir(root):
            if name.startswith('stats_'):
                with open('%s/%s/evicted_ms' % (root, name)) as stream:
                    out[name[6:]] = int(stream.read())
    except Exception:
        pass
    return out


class Smi:
    """Own-process KFD SMI events (queue eviction 9, queue restore 10, unmap 11) for one gpu id."""

    def __init__(self, gpu_id):
        self.counts, self.raw, self.error = {}, [], None
        try:
            kfd = os.open('/dev/kfd', os.O_RDWR | os.O_CLOEXEC)
            args = bytearray(struct.pack('II', gpu_id, 0))
            fcntl.ioctl(kfd, AMDKFD_IOC_SMI_EVENTS, args)
            self.fd = struct.unpack('II', args)[1]
            os.write(self.fd, struct.pack('Q', (1 << 8) | (1 << 9) | (1 << 10)))
            threading.Thread(target=self.run, daemon=True).start()
        except Exception as exc:
            self.error = repr(exc)

    def run(self):
        buffer = b''
        while True:
            try:
                select.select([self.fd], [], [], 1.0)
                buffer += os.read(self.fd, 4096)
            except BlockingIOError:
                continue
            except Exception as exc:
                self.error = repr(exc)
                return
            while b'\n' in buffer:
                line, buffer = buffer.split(b'\n', 1)
                text = line.decode(errors='replace')
                parts = text.split()
                key = parts[0] if parts else '?'
                if key == '9' and len(parts) >= 4:
                    key = 'evict_' + TRIGGER.get(int(parts[3], 16), parts[3])
                elif key == 'a':
                    key = 'restore_rescheduled' if text.rstrip().endswith('R') else 'restore'
                elif key == 'b':
                    key = 'unmap'
                self.counts[key] = self.counts.get(key, 0) + 1
                if len(self.raw) < 40:
                    self.raw.append(text)

    def snapshot(self):
        return dict(self.counts)


def worker():
    rank = int(os.environ['RANK'])
    out_dir = os.environ['KP_RUN_DIR']
    iters = int(os.environ.get('KP_ITERS', '30'))
    sys.path.insert(0, RUNTIME)
    os.chdir(RUNTIME)
    import torch
    import torch.distributed as dist
    torch.cuda.set_device(rank)
    device = torch.device('cuda', rank)
    torch.zeros(1, device=device)
    gpu_ids = []
    for node in sorted(os.listdir('/sys/class/kfd/kfd/topology/nodes'), key=int):
        with open('/sys/class/kfd/kfd/topology/nodes/%s/gpu_id' % node) as stream:
            value = int(stream.read())
        if value:
            gpu_ids.append(value)
    result = dict(rank=rank, pid=os.getpid(), phases=[], nccl={k: v for k, v in os.environ.items() if k.startswith(('NCCL_', 'RCCL_'))})

    def save():
        with open(os.path.join(out_dir, 'rank%d.json' % rank), 'w') as stream:
            json.dump(result, stream, indent=1)

    before_init = evicted_ms()
    dist.init_process_group(backend='gloo', init_method='file://' + os.path.join(out_dir, 'store'), world_size=4, rank=rank)
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
    comm = PyNcclCommunicator(group=dist.group.WORLD, device=device)
    result['comm'] = dict(available=comm.available, disabled=comm.disabled)
    own = max(evicted_ms(), key=lambda g: 0)  # all gpus report the same process-wide value
    smi = [Smi(g) for g in gpu_ids]
    result['smi_errors'] = [s.error for s in smi]
    state = dict(open=None)

    def watchdog():
        while True:
            opened = state['open']
            if opened is not None and time.time() - opened[1] > 60:
                result['stall'] = dict(phase=opened[0], evicted=evicted_ms(), smi=[s.snapshot() for s in smi])
                save()
                os._exit(86)
            time.sleep(1)

    threading.Thread(target=watchdog, daemon=True).start()
    value = torch.ones((512, 4096), dtype=torch.bfloat16, device=device)
    hold = []

    def reduce(name):
        state['open'] = (name, time.time())
        started = time.perf_counter()
        output = comm.all_reduce(value)
        torch.cuda.synchronize(device)
        state['open'] = None
        assert float(output[0, 0]) == 4.0
        return (time.perf_counter() - started) * 1e3

    def act_idle():
        time.sleep(0.05)

    def act_fork():
        subprocess.run(['/bin/true'])

    def act_pageable_copy():
        host = torch.empty(64 << 20, dtype=torch.uint8)
        host.fill_(1)
        moved = host.to(device)
        torch.cuda.synchronize(device)
        del moved, host

    def act_anon_churn():
        block = bytearray(256 << 20)
        block[::4096] = b'\x01' * len(block[::4096])
        del block

    def act_vram_grow():
        block = torch.empty(512 << 20, dtype=torch.uint8, device=device)
        block[::1 << 20] = 1
        hold.append(block)

    phases = [('idle', act_idle), ('fork', act_fork), ('pageable_copy', act_pageable_copy), ('anon_churn', act_anon_churn),
              ('vram_grow_0.5GiB', act_vram_grow), ('fork_high_vram', act_fork), ('idle_high_vram', act_idle)]
    result['init'] = dict(evicted_before=before_init, evicted_after=evicted_ms(), warm_ms=[reduce('warm') for _ in range(3)])
    for name, action in phases:
        dist.barrier()
        ev0, smi0, started, lat = evicted_ms(), [s.snapshot() for s in smi], time.time(), []
        for _ in range(iters):
            action()
            lat.append(reduce(name))
            time.sleep(0.1)
        ev1, wall = evicted_ms(), time.time() - started
        lat_sorted = sorted(lat)
        delta = {}
        for a, b in zip(smi0, [s.snapshot() for s in smi]):
            for k, v in b.items():
                delta[k] = delta.get(k, 0) + v - a.get(k, 0)
        result['phases'].append(dict(phase=name, wall_s=round(wall, 2), evicted_ms=max(ev1.values()) - max(ev0.values()),
                                     evicted_pct=round((max(ev1.values()) - max(ev0.values())) / wall / 10, 1),
                                     reduce_ms_median=round(lat_sorted[len(lat) // 2], 3), reduce_ms_max=round(lat_sorted[-1], 3),
                                     smi=delta, vram_gib=round(torch.cuda.memory_allocated(device) / 2**30, 2)))
        save()
    result['smi_raw'] = smi[rank].raw if rank < len(smi) else []
    result['ok'] = True
    save()
    dist.barrier()
    os._exit(0)


def main():
    out = os.environ.get('ARM_OUT', '.')
    summary = {}
    labels = os.environ.get('KP_LABELS', 'p2p_off,p2p_on').split(',')
    for label, disable in [x for x in (('p2p_off', '1'), ('p2p_on', '0')) if x[0] in labels]:
        run_dir = os.path.join(out, 'evict-' + label)
        os.makedirs(run_dir, exist_ok=True)
        env = dict(os.environ, KP_RUN_DIR=run_dir, NCCL_P2P_DISABLE=disable, NCCL_P2P_LEVEL='pxb', NCCL_PROTO='Simple',
                   RCCL_P2P_BATCH_ENABLE='1', RCCL_P2P_NET_DISABLE='1', RCCL_MSCCL_ENABLE='0', KP_WORKER='1')
        procs = []
        for rank in range(4):
            log = open(os.path.join(run_dir, 'rank%d.log' % rank), 'w')
            procs.append(subprocess.Popen([sys.executable, '-B', os.path.abspath(__file__)], env=dict(env, RANK=str(rank)),
                                          stdout=log, stderr=subprocess.STDOUT))
        deadline = time.time() + float(os.environ.get('KP_SUBRUN_S', '260'))
        while time.time() < deadline and any(p.poll() is None for p in procs):
            time.sleep(1)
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
        summary[label] = dict(exitcodes=[p.returncode for p in procs], ranks=ranks)
        time.sleep(5)
    complete = all(r.get('ok') for v in summary.values() for r in v['ranks'])
    with open(os.path.join(out, 'kp-p2p-evict.json'), 'w') as stream:
        json.dump(summary, stream, indent=1)
    with open(os.path.join(out, 'verdict.json'), 'w') as stream:
        json.dump(dict(p2p_gather=True, complete=complete, _run_id=os.environ.get('DSV4_RUN_ID'),
                       _revision=os.environ.get('DSV4_EXPERIMENT_REVISION')), stream)
    for label, v in summary.items():
        print(label, v['exitcodes'], json.dumps([[(p['phase'], p['evicted_pct'], p['reduce_ms_median'], p['smi']) for p in r.get('phases', [])]
                                                  for r in v['ranks'][:1]]))
    return 0


if __name__ == '__main__':
    if os.environ.get('KP_WORKER') == '1':
        worker()
    else:
        sys.exit(main())
