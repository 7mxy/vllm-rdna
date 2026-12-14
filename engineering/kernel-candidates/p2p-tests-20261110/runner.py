"""P2P fork-eviction tests on 4x V620 (kernel 6.8.0-147). Usage: runner.py <variant> [<variant> ...]

Runs the given variants back to back in ONE guarded session:
  preflight (kernel, no other GPU runner, C2 idle) -> stop dsv4-c2 -> take /tmp/dsv4-v620-performance.lock ->
  for each variant: boot a test vLLM server on :18322 (J20 production env + variant overrides, launched under strace
  for clone/fork/vfork/execve), monitor KFD evicted_ms of every process of the tree at 1 Hz and the kernel log,
  run client.py (warm, c1 8K, c4 8K), stop the server ->
  release lock -> start dsv4-c2 -> wait for health 200 -> one c1 request against prod for the exactness reference.
Stops a variant early on: eviction storm (any worker evicted > 40% of the last 30 s), GPU fault pattern in the kernel
log, startup over the cap, or client over its cap. Any GPU fault aborts all remaining variants.
Never edits production files; the env is read from serve_c2_j20.sh (read-only) and overridden in memory.

Variants:
  W  P2P off (= J20 prod env), warm/shared test cache, fork census. Reference outputs.
  A  P2P on (NCCL_P2P_DISABLE=0), everything else as J20 (as in j16kq2), cold cache.  Baseline reproduction.
  B  P2P on + TORCHINDUCTOR_COMPILE_THREADS=1 + spawn broker for subprocess calls from GPU processes
     + resource tracker pre-started + warm cache (from W).  No-fork attempt.
  P  (= A') P2P on, plain J20/J21 env (forks allowed), warm cache.
  C  B with HSA_FORCE_FINE_GRAIN_PCIE removed (J20 prod and B already set it to 1).
"""
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
LOCK = '/tmp/dsv4-v620-performance.lock'
def _prod_script():
    """The launcher dsv4-c2 actually runs (from the systemd drop-ins), e.g. serve_c2_j21.sh."""
    import glob
    found = None
    for conf in sorted(glob.glob(os.path.expanduser('~/.config/systemd/user/dsv4-c2.service.d/*.conf'))):
        for line in open(conf):
            m = re.search(r'^ExecStart=.*?(/\S+/serve_c2_\w+\.sh)', line.strip())
            if m:
                found = m.group(1)
    assert found, 'no launcher in dsv4-c2 drop-ins'
    return found


PROD_SCRIPT = _prod_script()
PROD_URL = 'http://127.0.0.1:18320'
PORT = 18322
URL = 'http://127.0.0.1:%d' % PORT
STARTUP_CAP = int(os.environ.get('P2PT_STARTUP_CAP', '1200'))
CLIENT_CAP = int(os.environ.get('P2PT_CLIENT_CAP', '600'))
STORM_FRAC = 0.40
FAULT_RE = re.compile(r'page fault|VM_L2_PROTECTION|GPU reset|ring \S+ timeout|gpu hang|BadTLP|BadDLLP|AER:|'
                      r'(amdgpu|kfd|drm).*(hang|timeout|fault|reset|failed)|Oops|BUG:|soft lockup|hard LOCKUP|hung_task', re.I)
EVICT_RE = re.compile(r'evict|restore_userptr|svm_range|hogged CPU', re.I)
WARM_CACHE = os.path.join(HERE, 'cache-warm')
PROD_CACHE = '/opt/deepseek-v41/build-history/rocm10/phase-c2/j16-prod/cache'


def log(msg):
    line = '%s %s' % (time.strftime('%H:%M:%SZ', time.gmtime()), msg)
    print(line, flush=True)
    with open(os.path.join(HERE, 'runs', 'runner.log'), 'a') as stream:
        stream.write(line + '\n')


def sh(cmd, timeout=60):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)


def prod_env_and_args():
    text = open(PROD_SCRIPT).read()
    body = text.split('env -i \\', 1)[1]
    env, args = {}, None
    for raw in body.splitlines():
        line = raw.strip().rstrip('\\').strip()
        if line.startswith('/opt/deepseek-v41/venv/bin/python -m vllm'):
            args = line.split(' >>')[0]
            break
        for token in re.findall(r'(\w+)=("[^"]*"|\S+)', line):
            env[token[0]] = token[1].strip('"')
    assert args and 'NCCL_P2P_DISABLE' in env, 'could not parse prod launcher'
    return env, args


def kfd_pids():
    try:
        return [int(p) for p in os.listdir('/sys/class/kfd/kfd/proc')]
    except Exception:
        return []


def evicted(pid):
    root = '/sys/class/kfd/kfd/proc/%d' % pid
    total = 0
    try:
        for name in os.listdir(root):
            if name.startswith('stats_'):
                total += int(open('%s/%s/evicted_ms' % (root, name)).read())
    except Exception:
        return None
    return total


def comm(pid):
    try:
        return open('/proc/%d/comm' % pid).read().strip()
    except Exception:
        return '?'


def descendants(root):
    kids = {}
    for name in os.listdir('/proc'):
        if name.isdigit():
            try:
                ppid = int(open('/proc/%s/stat' % name).read().rsplit(')', 1)[1].split()[1])
            except Exception:
                continue
            kids.setdefault(ppid, []).append(int(name))
    out, todo = [], [root]
    while todo:
        pid = todo.pop()
        for kid in kids.get(pid, []):
            out.append(kid)
            todo.append(kid)
    return out


def other_gpu_runners():
    """vLLM servers / window units not started by this runner."""
    found = []
    r = sh("systemctl --user list-units 'dsv4-j11-window@*' --no-legend --state=activating,active")
    if r.stdout.strip():
        found.append('window unit: ' + r.stdout.strip())
    r = sh('systemctl --user show -p MainPID --value dsv4-c2')
    c2 = int(r.stdout.strip() or 0)
    c2_tree = set(descendants(c2)) | {c2} if c2 else set()
    for pid in kfd_pids():
        if pid not in c2_tree and pid != os.getpid():
            found.append('kfd process %d %s' % (pid, comm(pid)))
    return found


def health(url, timeout=5):
    try:
        return urllib.request.urlopen(url + '/health', timeout=timeout).status == 200
    except Exception:
        return False


class KernelLog:
    def __init__(self, path):
        self.path, self.fault, self.evict_lines = path, [], 0
        self.proc = subprocess.Popen(['journalctl', '-k', '-f', '-n', '0', '-o', 'short-iso', '--no-pager'],
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        with open(self.path, 'a') as out:
            for line in self.proc.stdout:
                out.write(line)
                out.flush()
                if EVICT_RE.search(line):
                    self.evict_lines += 1
                if FAULT_RE.search(line) and not EVICT_RE.search(line):
                    self.fault.append(line.strip())

    def stop(self):
        self.proc.terminate()


def kill_tree(proc, pids_seen):
    pids = set(descendants(proc.pid)) | {proc.pid} | set(pids_seen)
    for sig, wait in ((signal.SIGINT, 30), (signal.SIGTERM, 30), (signal.SIGKILL, 15)):
        alive = [p for p in pids if os.path.exists('/proc/%d' % p) and comm(p) != '?']
        if not alive:
            break
        for p in alive:
            try:
                os.kill(p, sig)
            except Exception:
                pass
        end = time.time() + wait
        while time.time() < end and any(os.path.exists('/proc/%d' % p) for p in alive):
            time.sleep(1)
    try:
        proc.wait(timeout=10)
    except Exception:
        pass
    left = [p for p in pids if os.path.exists('/proc/%d' % p)]
    return left


def variant_env(name, out):
    env, args = prod_env_and_args()
    args = args.replace('"$PORT"', str(PORT)).replace('--port 18320', '--port %d' % PORT)
    env['PORT'] = str(PORT)
    cache = os.path.join(out, 'cache') if name == 'A' else WARM_CACHE  # P (= A'): P2P on, forks allowed, warm cache
    for sub in ('tmp', 'triton', 'vllm', 'xdg', 'torch-ext'):
        os.makedirs(os.path.join(cache, sub), exist_ok=True)
    # ZMQ IPC socket paths live under TMPDIR and must stay < 108 chars (run A failed on this): short per-variant TMPDIR.
    short_tmp = '/tmp/p2pt-%s' % name
    os.makedirs(short_tmp, exist_ok=True)
    env.update(TMPDIR=short_tmp, TRITON_CACHE_DIR=cache + '/triton', VLLM_CACHE_ROOT=cache + '/vllm',
               XDG_CACHE_HOME=cache + '/xdg', TORCH_EXTENSIONS_DIR=cache + '/torch-ext',
               ARM_OUT=out, DSV4_CORRECTNESS_PROOF_DIR=out + '/proofs', P2PT_OUT=out, P2PT_FORKLOG='1',
               PYTHONPATH=os.path.join(HERE, 'hook') + ':' + env['PYTHONPATH'])
    os.makedirs(out + '/proofs', exist_ok=True)
    if name in ('A', 'P', 'B', 'C'):
        env['NCCL_P2P_DISABLE'] = '0'
    if name in ('B', 'C'):
        env.update(TORCHINDUCTOR_COMPILE_THREADS='1', P2PT_BROKER='1')
    if name == 'C':
        env.pop('HSA_FORCE_FINE_GRAIN_PCIE', None)
    return env, args


def run_variant(name):
    out = os.path.join(HERE, 'runs', '%s-%s' % (name, time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())))
    os.makedirs(out)
    env, args = variant_env(name, out)
    json.dump(dict(variant=name, prod_script=PROD_SCRIPT, env=env, args=args), open(out + '/launch.json', 'w'), indent=1)
    klog = KernelLog(out + '/kernel.log')
    cmd = ('exec /usr/bin/strace -f --seccomp-bpf -qq -tt -e trace=clone,clone3,fork,vfork,execve -e signal=none '
           '-o %s/strace.log %s' % (out, args))
    serverlog = open(out + '/server.log', 'w')
    t0 = time.time()
    proc = subprocess.Popen(['/bin/bash', '-c', cmd], env=env, cwd=env['CAMPAIGN_TREE'], stdout=serverlog,
                            stderr=subprocess.STDOUT, start_new_session=True)
    log('%s: started server pid %d -> %s' % (name, proc.pid, out))
    samples = open(out + '/evict-samples.jsonl', 'w')
    hist, pids_seen, names = {}, set(), {}
    result = dict(variant=name, out=out, stop_reason=None)
    client = None
    phase = 'startup'
    while True:
        now = time.time()
        tree = set(descendants(proc.pid))
        pids_seen |= tree
        row = dict(t=round(now - t0, 1), phase=phase)
        for pid in sorted(tree & set(kfd_pids())):
            value = evicted(pid)
            if value is None:
                continue
            names[pid] = comm(pid)
            row[str(pid)] = value
            hist.setdefault(pid, []).append((now, value))
        samples.write(json.dumps(row) + '\n')
        samples.flush()
        storm = []
        for pid, series in hist.items():
            old = [v for (t, v) in series if now - t >= 30]
            if old and names.get(pid, '').startswith('VLLM::Worker'):
                frac = (series[-1][1] - old[-1]) / 1000.0 / 30.0
                if frac > STORM_FRAC:
                    storm.append((pid, names[pid], round(frac, 2)))
        if storm:
            result['stop_reason'] = 'eviction_storm %s' % storm
            break
        if klog.fault:
            result['stop_reason'] = 'kernel_fault'
            result['fault_lines'] = klog.fault[:20]
            break
        if proc.poll() is not None:
            result['stop_reason'] = 'server_exited rc=%s' % proc.returncode
            break
        if phase == 'startup':
            if health(URL):
                phase = 'client'
                result['startup_s'] = round(now - t0, 1)
                log('%s: healthy after %.0f s' % (name, now - t0))
                tc = now
                client = subprocess.Popen([sys.executable, '-B', os.path.join(HERE, 'client.py'), URL, out + '/client.json'],
                                          stdout=open(out + '/client.log', 'w'), stderr=subprocess.STDOUT)
            elif now - t0 > STARTUP_CAP:
                result['stop_reason'] = 'startup_cap'
                break
        elif phase == 'client':
            if client.poll() is not None:
                result['stop_reason'] = 'client_done rc=%s' % client.returncode
                break
            if now - tc > CLIENT_CAP:
                result['stop_reason'] = 'client_cap'
                client.kill()
                break
        time.sleep(1)
    result['wall_s'] = round(time.time() - t0, 1)
    # final eviction totals per process
    result['evicted_ms_final'] = {'%d %s' % (pid, names.get(pid)): series[-1][1] for pid, series in hist.items()}
    result['evicted_ms_at_health'] = None
    if 'startup_s' in result:
        th = t0 + result['startup_s']
        result['evicted_ms_at_health'] = {'%d %s' % (pid, names.get(pid)): max([v for (t, v) in s if t <= th] or [0])
                                          for pid, s in hist.items()}
    if client and client.poll() is None:
        client.kill()
    left = kill_tree(proc, pids_seen)
    result['left_alive'] = left
    time.sleep(3)
    klog.stop()
    result['kernel_evict_lines'] = klog.evict_lines
    result['kernel_fault'] = bool(klog.fault)
    samples.close()
    json.dump(result, open(out + '/result.json', 'w'), indent=1)
    log('%s: %s (wall %.0f s, left %s)' % (name, result['stop_reason'], result['wall_s'], left))
    return result


def restore_c2(lockfd):
    if lockfd is not None:
        os.close(lockfd)
    log('restoring dsv4-c2')
    sh('systemctl --user start --no-block dsv4-c2')
    end = time.time() + 1800
    while time.time() < end:
        if health(PROD_URL):
            log('dsv4-c2 healthy')
            return True
        time.sleep(10)
    log('dsv4-c2 NOT healthy after 30 min')
    return False


def main():
    variants = sys.argv[1:]
    assert variants and all(v in 'WAPBC' for v in variants)
    os.makedirs(os.path.join(HERE, 'runs'), exist_ok=True)
    assert os.uname().release == '6.8.0-147-generic', os.uname().release
    others = other_gpu_runners()
    if others:
        log('ABORT: other GPU runner active: %s' % others)
        return 2
    try:
        busy = urllib.request.urlopen(PROD_URL + '/metrics', timeout=10).read().decode()
        running = [l for l in busy.splitlines() if l.startswith('vllm:num_requests_running')]
        if any(float(l.rsplit(' ', 1)[1]) > 0 for l in running):
            log('ABORT: C2 is serving requests: %s' % running)
            return 2
    except Exception as exc:
        log('note: C2 metrics unavailable (%r)' % (exc,))
    if not os.path.isdir(WARM_CACHE):
        shutil.copytree(PROD_CACHE, WARM_CACHE, symlinks=True)
        log('seeded warm cache from prod cache copy')
    log('prod launcher: %s' % PROD_SCRIPT)
    log('stopping dsv4-c2 for variants %s' % variants)
    sh('systemctl --user stop dsv4-c2', timeout=300)
    end = time.time() + 120
    while time.time() < end and any(comm(p).startswith('VLLM') or 'python' in comm(p) for p in kfd_pids()):
        time.sleep(2)
    import fcntl
    lockfd = os.open(LOCK, os.O_RDWR | os.O_CREAT)
    try:
        fcntl.flock(lockfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        log('ABORT: lock busy after stopping C2')
        os.close(lockfd)
        restore_c2(None)
        return 2
    log('lock taken')
    results = []
    try:
        for name in variants:
            if kfd_pids():
                log('ABORT before %s: leftover KFD processes %s' % (name, [(p, comm(p)) for p in kfd_pids()]))
                break
            res = run_variant(name)
            results.append(res)
            if res.get('kernel_fault') or res.get('left_alive'):
                log('ABORT remaining variants (fault or leftover processes)')
                break
    finally:
        ok = restore_c2(lockfd)
        ref = os.path.join(HERE, 'runs', 'prod-ref-%s.json' % time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()))
        if ok:
            r = sh('%s -B %s %s %s' % (sys.executable, os.path.join(HERE, 'client.py'), PROD_URL, ref), timeout=900)
            log('prod reference client: %s' % r.stdout.strip())
        json.dump(dict(results=results, c2_healthy=ok), open(os.path.join(HERE, 'runs', 'session-%d.json' % time.time()), 'w'),
                  indent=1)
    return 0


if __name__ == '__main__':
    sys.exit(main())
