"""P2P stall probe. Default OFF: DSV4_KP_P2P_PROBE=1. Diagnostic only, never for production.

Question it answers: when the TP all-reduce stalls with NCCL_P2P_DISABLE=0, is it
  (a) an earlier asynchronous kernel that never finishes (pre-sync never returns),
  (b) the collective itself (pre-sync returns, post-sync never returns) with the process's KFD queues
      EVICTED (evicted_ms climbs, a tiny kernel on a fresh stream also hangs, card idle), or
  (c) the collective itself with queues live (fresh-stream kernel completes; RCCL kernel waits on a peer).

Per worker it writes to $ARM_OUT:
  kp-p2p-calls-pid<pid>.jsonl    one line per PyNcclCommunicator.all_reduce (bounded)
  kp-p2p-sample-pid<pid>.jsonl   1 Hz: own KFD evicted_ms / vram / sdma per gpu, busy% of the 4 cards
  kp-p2p-stall-pid<pid>.json     written once if a collective stays open > DSV4_KP_P2P_STALL_S (45)
  kp-p2p-stack-pid<pid>.txt      Python stacks of all threads at the stall
After a stall it keeps sampling DSV4_KP_P2P_LINGER_S (40) seconds, then exits the worker (code 86) so the
window ends instead of waiting for the startup deadline.
Synchronizes are only issued outside stream capture and only for the first DSV4_KP_P2P_SYNC_N (600) calls.
"""
import functools
import importlib.abc
import json
import os
import sys
import threading
import time

FLAG = 'DSV4_KP_P2P_PROBE'
TARGET = 'vllm.distributed.device_communicators.pynccl'
CARDS = ('0000:03:00.0', '0000:83:00.0', '0000:86:00.0', '0000:c3:00.0')
_state = dict(n=0, open=None, last_exit=None, stalled=False, sampler=False, lines=0)
_lock = threading.Lock()


def enabled():
    return os.environ.get(FLAG) == '1'


def _out(name):
    return os.path.join(os.environ.get('ARM_OUT', '/tmp'), name % os.getpid())


def _append(name, row):
    try:
        with open(_out(name), 'a') as stream:
            stream.write(json.dumps(row) + '\n')
    except Exception:
        pass


def _read(path):
    try:
        with open(path) as stream:
            return stream.read().strip()
    except Exception:
        return None


def kfd_snapshot(pid=None):
    """Own KFD per-gpu counters: {gpuid: {evicted_ms, vram, sdma}} plus queue count."""
    root = '/sys/class/kfd/kfd/proc/%d' % (pid or os.getpid())
    out = {}
    try:
        names = os.listdir(root)
    except Exception:
        return None
    for name in names:
        if name.startswith('stats_'):
            gpu = name[6:]
            out[gpu] = dict(evicted_ms=_read('%s/%s/evicted_ms' % (root, name)), vram=_read('%s/vram_%s' % (root, gpu)),
                            sdma=_read('%s/sdma_%s' % (root, gpu)))
    try:
        out['queues'] = len(os.listdir(root + '/queues'))
    except Exception:
        pass
    return out


def busy():
    return [_read('/sys/bus/pci/devices/%s/gpu_busy_percent' % bdf) for bdf in CARDS]


def _fresh_stream_test(device, result):
    """Does a tiny kernel on a brand new stream complete while the collective is stuck?"""
    import torch
    for index in range(2):
        key = 'fresh%d' % index
        result[key] = 'started'
        try:
            stream = torch.cuda.Stream(device=device)
            started = time.time()
            with torch.cuda.stream(stream):
                value = torch.ones(1024, device=device)
                value.add_(1.0)
            stream.synchronize()
            result[key] = 'done %.3fs sum=%s' % (time.time() - started, float(value.sum().item()))
        except Exception as exc:
            result[key] = 'error %r' % (exc,)


def _on_stall(opened):
    import faulthandler
    import subprocess
    info = dict(pid=os.getpid(), t=time.time(), open=opened, last_exit=_state['last_exit'], kfd=kfd_snapshot(), busy=busy())
    try:
        with open(_out('kp-p2p-stack-pid%d.txt'), 'w') as stream:
            faulthandler.dump_traceback(file=stream, all_threads=True)
    except Exception as exc:
        info['stack_error'] = repr(exc)
    fresh = {}
    info['fresh'] = fresh
    worker = threading.Thread(target=_fresh_stream_test, args=(opened.get('device'), fresh), daemon=True)
    worker.start()
    worker.join(timeout=15)
    info['fresh_after_15s'] = dict(fresh)
    try:
        info['dmesg_tail'] = subprocess.run(['journalctl', '-k', '-n', '25', '--no-pager', '-o', 'short-iso'],
                                            capture_output=True, text=True, timeout=10).stdout[-4000:]
    except Exception as exc:
        info['dmesg_error'] = repr(exc)
    try:
        with open(_out('kp-p2p-stall-pid%d.json'), 'w') as stream:
            json.dump(info, stream, indent=1)
    except Exception:
        pass
    return fresh


def _sampler():
    stall_s = float(os.environ.get('DSV4_KP_P2P_STALL_S', '45'))
    linger = float(os.environ.get('DSV4_KP_P2P_LINGER_S', '40'))
    max_lines = int(os.environ.get('DSV4_KP_P2P_SAMPLES', '2400'))
    stalled_at, fresh = None, None
    while True:
        now = time.time()
        opened = _state['open']
        age = None if opened is None else now - opened['t_open']
        if _state['lines'] < max_lines or stalled_at is not None:
            _state['lines'] += 1
            _append('kp-p2p-sample-pid%d.jsonl', dict(t=round(now, 3), n=_state['n'], open_n=None if opened is None else opened['n'],
                                                      open_phase=None if opened is None else opened['phase'],
                                                      open_age=None if age is None else round(age, 2), kfd=kfd_snapshot(), busy=busy(),
                                                      fresh=None if fresh is None else dict(fresh)))
        if stalled_at is None and age is not None and age > stall_s:
            stalled_at = now
            _state['stalled'] = True
            fresh = _on_stall(dict(opened))
        if stalled_at is not None and now - stalled_at > linger:
            _append('kp-p2p-sample-pid%d.jsonl', dict(t=round(time.time(), 3), event='exit86', still_open=_state['open'] is not None,
                                                      fresh=dict(fresh or {})))
            os._exit(86)
        time.sleep(1.0)


def _start_sampler():
    with _lock:
        if not _state['sampler']:
            _state['sampler'] = True
            threading.Thread(target=_sampler, name='kp-p2p-sampler', daemon=True).start()


def install_module(module):
    import torch
    cls = module.PyNcclCommunicator
    original = cls.all_reduce
    if getattr(original, '_kp_p2p', False):
        return
    sync_n = int(os.environ.get('DSV4_KP_P2P_SYNC_N', '600'))
    log_n = int(os.environ.get('DSV4_KP_P2P_LOG_N', '1200'))

    @functools.wraps(original)
    def all_reduce(self, in_tensor, *args, **kwargs):
        if getattr(self, 'disabled', False):
            return original(self, in_tensor, *args, **kwargs)
        _state['n'] += 1
        n = _state['n']
        _start_sampler()
        device = in_tensor.device
        capturing = bool(torch.cuda.is_current_stream_capturing())
        probe = n <= sync_n and not capturing
        row = dict(n=n, numel=in_tensor.numel(), dtype=str(in_tensor.dtype).split('.')[-1], capturing=capturing, t0=time.time())
        if probe:
            _state['open'] = dict(n=n, phase='pre_sync', t_open=row['t0'], numel=row['numel'], dtype=row['dtype'], device=str(device))
            torch.cuda.synchronize(device)
            row['pre_sync_ms'] = round((time.time() - row['t0']) * 1e3, 3)
            started = time.time()
            _state['open'] = dict(n=n, phase='collective', t_open=started, numel=row['numel'], dtype=row['dtype'], device=str(device))
            output = original(self, in_tensor, *args, **kwargs)
            row['enqueue_ms'] = round((time.time() - started) * 1e3, 3)
            torch.cuda.synchronize(device)
            row['collective_ms'] = round((time.time() - started) * 1e3, 3)
            _state['open'] = None
            _state['last_exit'] = dict(n=n, t=time.time())
        else:
            output = original(self, in_tensor, *args, **kwargs)
        if n <= log_n:
            _append('kp-p2p-calls-pid%d.jsonl', row)
        return output

    all_reduce._kp_p2p = True
    cls.all_reduce = all_reduce
    _append('kp-p2p-calls-pid%d.jsonl', dict(event='installed', pid=os.getpid(), t=time.time(),
                                             nccl={k: v for k, v in os.environ.items() if k.startswith(('NCCL_', 'RCCL_'))}))


def install_import_hook():
    if not enabled():
        return
    if os.environ.get('DSV4_KP_P2P_RCCL_LOG') == '1' and 'ARM_OUT' in os.environ:
        os.environ.setdefault('NCCL_DEBUG', 'INFO')
        os.environ.setdefault('NCCL_DEBUG_SUBSYS', 'INIT,P2P')
        os.environ.setdefault('NCCL_DEBUG_FILE', os.path.join(os.environ['ARM_OUT'], 'rccl-%h-%p.log'))
    previous = tuple(sys.meta_path)

    class Loader(importlib.abc.Loader):
        def __init__(self, original):
            self.original = original

        def create_module(self, spec):
            return self.original.create_module(spec)

        def exec_module(self, module):
            self.original.exec_module(module)
            install_module(module)

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != TARGET:
                return None
            for finder in previous:
                method = getattr(finder, 'find_spec', None)
                spec = method(fullname, path, target) if method else None
                if spec is not None:
                    spec.loader = Loader(spec.loader)
                    return spec
            return None

    sys.meta_path.insert(0, Finder())
    if TARGET in sys.modules:
        install_module(sys.modules[TARGET])
