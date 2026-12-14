"""P2P fork-eviction test hook (2026-11-10). Test-only, never for production.

Runs first in every Python process of the test server, then chains to the frozen production J20 hook chain
(prod-j20/hook/sitecustomize.py, unchanged).

P2PT_FORKLOG=1  log every Python-level process creation (os.fork, os.posix_spawn*, _posixsubprocess.fork_exec, which
                subprocess and multiprocessing use) to $P2PT_OUT/forks-<pid>.jsonl with: time, process title, argv,
                whether this process has a GPU fd open at that moment (/dev/kfd or /dev/dri/renderD*), and the Python stack.
                Forks from a process holding a GPU fd are the dangerous ones (upstream 1f02f2044bda: close-on-exec in the
                child runs amdgpu_flush -> amdgpu_vm_wait_idle on the parent's VM and evicts the parent's KFD queues).
P2PT_BROKER=1   start a GPU-free "spawn broker" child at interpreter start (before torch/HIP open any GPU fd) and route
                subprocess.run / check_output / check_call / call / getoutput / getstatusoutput through it whenever the
                calling process already holds a GPU fd. The broker forks, so the GPU process never does.
                Also pre-starts the multiprocessing resource tracker before GPU init.
Native (C/C++) forks are not visible here; the runner records those with strace.
"""
import json
import os
import sys
import time
import traceback

OUT = os.environ.get('P2PT_OUT', '/tmp')
_PID = os.getpid()


def _title():
    try:
        with open('/proc/self/comm') as stream:
            return stream.read().strip()
    except Exception:
        return '?'


def gpu_fds():
    found = []
    try:
        for name in os.listdir('/proc/self/fd'):
            try:
                target = os.readlink('/proc/self/fd/' + name)
            except OSError:
                continue
            if target == '/dev/kfd' or target.startswith('/dev/dri/'):
                found.append(target)
    except Exception:
        pass
    return sorted(set(found))


def _log(kind, argv=None, via=None):
    try:
        row = dict(t=round(time.time(), 3), pid=os.getpid(), comm=_title(), kind=kind, via=via,
                   argv=[str(a) for a in (argv or [])][:12], gpu_fds=gpu_fds(),
                   stack=''.join(traceback.format_stack(limit=18)[:-2])[-3000:])
        with open(os.path.join(OUT, 'forks-%d.jsonl' % os.getpid()), 'a') as stream:
            stream.write(json.dumps(row) + '\n')
    except Exception:
        pass


# ---------------------------------------------------------------- spawn broker
_broker = None


def _broker_main(sock):
    import pickle
    import socket
    import subprocess
    import struct
    os.environ.pop('P2PT_BROKER', None)
    conn = socket.socket(fileno=sock)

    def recv():
        head = b''
        while len(head) < 8:
            part = conn.recv(8 - len(head))
            if not part:
                return None
            head += part
        size = struct.unpack('Q', head)[0]
        body = b''
        while len(body) < size:
            part = conn.recv(min(1 << 20, size - len(body)))
            if not part:
                return None
            body += part
        return pickle.loads(body)

    while True:
        job = recv()
        if job is None:
            os._exit(0)
        name, args, kwargs = job
        try:
            result = ('ok', getattr(subprocess, name)(*args, **kwargs))
        except BaseException as exc:  # noqa: BLE001 - forwarded to the caller
            result = ('err', exc)
        try:
            blob = pickle.dumps(result)
        except Exception as exc:
            blob = pickle.dumps(('err', RuntimeError('broker: unpicklable result %r' % (exc,))))
        conn.sendall(struct.pack('Q', len(blob)) + blob)


def _start_broker():
    global _broker
    import socket
    parent, child = socket.socketpair()
    pid = os.fork()
    if pid == 0:
        parent.close()
        try:
            _broker_main(child.detach())
        finally:
            os._exit(0)
    child.close()
    import threading
    _broker = dict(pid=pid, sock=parent, lock=threading.Lock())


def _via_broker(name, args, kwargs):
    import pickle
    import struct
    with _broker['lock']:
        blob = pickle.dumps((name, args, kwargs))
        _broker['sock'].sendall(struct.pack('Q', len(blob)) + blob)
        head = b''
        while len(head) < 8:
            part = _broker['sock'].recv(8 - len(head))
            if not part:
                raise RuntimeError('p2pt broker died')
            head += part
        size = struct.unpack('Q', head)[0]
        body = b''
        while len(body) < size:
            body += _broker['sock'].recv(min(1 << 20, size - len(body)))
    status, value = pickle.loads(body)
    if status == 'err':
        raise value
    return value


def _brokerable(kwargs):
    # Things that cannot cross a process boundary: callables, open file objects other than ints/PIPE/DEVNULL.
    import subprocess
    if kwargs.get('preexec_fn') is not None:
        return False
    for key in ('stdin', 'stdout', 'stderr'):
        value = kwargs.get(key)
        if value not in (None, subprocess.PIPE, subprocess.DEVNULL, subprocess.STDOUT):
            return False
    if kwargs.get('pass_fds'):
        return False
    return True


def _install_broker_wrappers():
    import functools
    import subprocess
    for name in ('run', 'check_output', 'check_call', 'call', 'getoutput', 'getstatusoutput'):
        original = getattr(subprocess, name)

        def make(name, original):
            @functools.wraps(original)
            def wrapper(*args, **kwargs):
                if _broker is not None and os.getpid() == _PID and gpu_fds() and _brokerable(kwargs):
                    if os.environ.get('P2PT_FORKLOG') == '1':
                        _log('brokered', argv=args[0] if args and isinstance(args[0], (list, tuple)) else [args[0] if args else '?'],
                             via='subprocess.' + name)
                    return _via_broker(name, args, kwargs)
                return original(*args, **kwargs)
            return wrapper
        setattr(subprocess, name, make(name, original))


# ---------------------------------------------------------------- fork logging
def _install_forklog():
    import functools
    import _posixsubprocess
    original_fork_exec = _posixsubprocess.fork_exec

    @functools.wraps(original_fork_exec)
    def fork_exec(*args, **kwargs):
        argv = args[0] if args else None
        _log('fork_exec', argv=argv if isinstance(argv, (list, tuple)) else [argv], via='_posixsubprocess.fork_exec')
        return original_fork_exec(*args, **kwargs)
    _posixsubprocess.fork_exec = fork_exec

    original_fork = os.fork

    @functools.wraps(original_fork)
    def fork():
        _log('fork', via='os.fork')
        return original_fork()
    os.fork = fork

    for name in ('posix_spawn', 'posix_spawnp'):
        if hasattr(os, name):
            original = getattr(os, name)

            def make(name, original):
                @functools.wraps(original)
                def spawn(path, argv, *args, **kwargs):
                    _log(name, argv=argv, via='os.' + name)
                    return original(path, argv, *args, **kwargs)
                return spawn
            setattr(os, name, make(name, original))


if os.environ.get('P2PT_BROKER') == '1':
    try:
        cmdline = open('/proc/self/cmdline', 'rb').read()
    except Exception:
        cmdline = b''
    # Only the vLLM processes (API server, EngineCore and workers are all multiprocessing spawn children or the
    # vllm CLI itself). Helper interpreters (resource tracker, compile workers) do not get a broker.
    if b'spawn_main' in cmdline or b'vllm.entrypoints' in cmdline:
        try:
            _start_broker()
            _install_broker_wrappers()
        except Exception as exc:
            _log('broker_start_failed', argv=[repr(exc)])
        try:
            from multiprocessing import resource_tracker
            resource_tracker.ensure_running()
        except Exception as exc:
            _log('resource_tracker_prestart_failed', argv=[repr(exc)])

if os.environ.get('P2PT_FORKLOG') == '1':
    try:
        _install_forklog()
    except Exception as exc:
        _log('forklog_install_failed', argv=[repr(exc)])

import runpy  # noqa: E402

runpy.run_path('/opt/deepseek-v41/kernels/prod-j20/hook/sitecustomize.py')
