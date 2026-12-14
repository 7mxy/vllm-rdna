"""Unmodified production launcher, 20-minute ceiling, owned-descendant cleanup."""
import json
import os
import signal
import subprocess
from pathlib import Path

import psutil

out = Path('/opt/deepseek-v41/host/w4a8_runs/dsv4-k160-bf16-trace/qualification-20261022T2220Z')
out.mkdir(exist_ok=False)
launcher = '/opt/deepseek-v41/host/w4a8_runs/dsv4-k160-bf16-trace/prefetch8-defaulton-validate-20261022T075250Z/serve.sh'
owned = {}


def stop(sig, frame):
    raise SystemExit(128 + sig)


signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
try:
    with (out / 'launcher.out').open('x') as log:
        proc = subprocess.Popen(
            ['bash', launcher], env=dict(os.environ, LOG=str(out / 'serve.log')),
            # Retain the tracked process session so external tree-stop also
            # reaches workers if the supervisor is killed before finally.
            stdout=log, stderr=subprocess.STDOUT,
        )
        (out / 'supervisor.json').write_text(json.dumps({
            'supervisor_pid': os.getpid(), 'launcher_pid': proc.pid,
            'deadline_seconds': 1200,
        }))
        print('SERVER_STARTED', proc.pid, str(out), flush=True)
        proc.wait(timeout=1200)
finally:
    for child in psutil.Process().children(recursive=True):
        owned[child.pid] = child
    for child in reversed(list(owned.values())):
        try:
            child.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(list(owned.values()), timeout=8)
    for child in alive:
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(alive, timeout=5)
    (out / 'cleanup.json').write_text(json.dumps({
        'surviving_owned_pids': [p.pid for p in alive], 'owned_pids': list(owned),
    }))
    print('OWNED_CLEANUP_DONE', [p.pid for p in alive], flush=True)
