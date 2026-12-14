"""One existing order validation: hard 35m diagnostic and 45m including restore."""
import fcntl
import importlib.util
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OLD = ROOT / 'claude-performance'
spec = importlib.util.spec_from_file_location('established_handoff', OLD / 'execute_boundary43.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
m.HERE, m.ROOT, m.REVISION = HERE, ROOT, 'order20261104'
m.QUEUE = HERE / 'queue-order.json'
original_preflight = m.preflight
TOTAL_END = None


def preflight():
    shutdown = subprocess.run(['shutdown', '--show'], capture_output=True, text=True, timeout=10)
    if (shutdown.stdout + shutdown.stderr).strip() != 'No scheduled shutdown.':
        raise RuntimeError('Scheduled shutdown; refuse C2 interruption')
    if shutil.disk_usage('<MODEL_VOLUME>').free < 15 * 1024 ** 3:
        raise RuntimeError('Insufficient capture volume capacity')
    with urllib.request.urlopen('http://127.0.0.1:18320/health', timeout=5) as health:
        if health.status != 200:
            raise RuntimeError('C2 is not healthy')
    return original_preflight()


def restore(result):
    signal.alarm(0)
    result['authorization'] = 'User 2026-11-04T07:30:12Z: one pending order-only validation, 45 minutes including restoration; publish findings after C2 healthy'
    if m.clients() or m.competitors():
        result['restore_blocked_clients'] = sorted(m.clients())
        raise RuntimeError('Unrecovered/other owner; will not interfere with it')
    m.free_lock()
    subprocess.run(['systemctl', '--user', 'reset-failed', 'dsv4-c2.service'], check=True, timeout=10)
    subprocess.run(['systemctl', '--user', 'start', '--no-block', 'dsv4-c2.service'], check=True, timeout=30)
    while time.monotonic() < TOTAL_END:
        state = m.service()
        if state['ActiveState'] == 'failed':
            raise RuntimeError('C2 restore entered failed state')
        try:
            with urllib.request.urlopen('http://127.0.0.1:18320/health', timeout=3) as response:
                if response.status == 200 and state['ActiveState'] == 'active':
                    result['c2_restored'] = dict(utc=m.utc(), MainPID=state['MainPID'], health=200)
                    break
        except OSError:
            pass
        time.sleep(2)
    else:
        raise TimeoutError('C2 restoration reached 45-minute total budget')
    parent = m.psutil.Process(int(state['MainPID']))
    owned = {parent.pid, *(p.pid for p in parent.children(recursive=True))}
    clients = m.clients()
    holders = set(m.lock_holders(Path('/proc/locks').read_text(), m.LOCK.stat()))
    result['restored_ownership'] = dict(owned=sorted(owned), kfd=sorted(clients), lock_holders=sorted(holders))
    if not clients or not clients <= owned or not holders or not holders <= owned:
        raise RuntimeError('Restored C2 GPU/KFD/lock ownership mismatch')


def deadline(signum, frame):
    raise TimeoutError('35-minute diagnostic cutoff; final ten minutes reserved for C2 restoration')


m.preflight, m.restore = preflight, restore
if __name__ == '__main__':
    with (OLD / 'boundary43-controller.lock').open('a+') as shared, \
         (ROOT / 'max-performance-20261031/boundary43-controller.lock').open('a+') as maximum:
        fcntl.flock(shared, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(maximum, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if '--execute' in sys.argv:
            TOTAL_END = time.monotonic() + 2700
            signal.signal(signal.SIGALRM, deadline)
            signal.alarm(2100)
        raise SystemExit(m.main())
