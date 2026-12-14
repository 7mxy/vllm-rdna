"""Read-only C2 health, original flags, mapped binary and ownership verification."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import urllib.request

import psutil

CAMPAIGN = Path('/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-recovery-20261027')
sys.path.insert(0, str(CAMPAIGN / 'kilo-fair-prefill'))
from launcher_guard import lock_holders


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('revision')
    args = parser.parse_args()
    root = CAMPAIGN / 'fast-correct-dspark-20261104'
    before = json.loads((root / ('boundary43-c2-handoff-' + args.revision) / 'c2-before-stop/manifest.json').read_text())
    show = subprocess.check_output(['systemctl', '--user', 'show', 'dsv4-c2.service'], text=True)
    state = dict(line.split('=', 1) for line in show.splitlines() if '=' in line)
    assert state['ActiveState'] == 'active' and state['SubState'] == 'running'
    with urllib.request.urlopen('http://127.0.0.1:18320/health', timeout=10) as response:
        assert response.status == 200
    owner = psutil.Process(int(state['MainPID']))
    owned = {owner.pid, *(p.pid for p in owner.children(recursive=True))}
    kfd = {int(p.name) for p in Path('/sys/class/kfd/kfd/proc').iterdir()}
    holders = set(lock_holders(Path('/proc/locks').read_text(), Path('/tmp/dsv4-v620-performance.lock').stat()))
    assert kfd <= owned and holders and holders <= owned
    checked_files = []
    for name, entry in before['files'].items():
        if '/logs/' in name or '/ckpt/' in name:
            continue
        assert sha(name) == entry['sha256'], name
        checked_files.append(name)
    expected = dict(re.findall(r'^([0-9a-f]{64})\s+(\S+\.so)$', Path('/opt/deepseek-v41/build-history/rocm10/phase-c2/EXTENSION-MANIFEST.txt').read_text(), re.M))
    expected = {name: digest for digest, name in expected.items()}
    binaries = {}
    for pid in sorted(kfd):
        env = psutil.Process(pid).environ()
        relevant = {k: v for k, v in env.items() if k.startswith(('VLLM_', 'NCCL_', 'ROCM_', 'HIP_', 'HSA_', 'ROCR_')) or k in ('LD_LIBRARY_PATH', 'PYTHONPATH', 'PATH', 'VENV', 'MODEL', 'PORT')}
        assert any(relevant == old['environment'] for old in before['processes']), ('production environment drift', pid)
        for line in (Path('/proc') / str(pid) / 'maps').read_text().splitlines():
            fields = line.split(maxsplit=5)
            if len(fields) == 6:
                path = Path(fields[-1])
                if path.name in expected:
                    assert str(path).startswith('/opt/deepseek-v41/build-history/rocm10/src/vllm-rdna-v031-rocm101/vllm/'), path
                    binaries[str(path)] = sha(path)
                    assert binaries[str(path)] == expected[path.name], path
    assert any('_C_stable_libtorch' in p for p in binaries)
    report = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        revision=args.revision, active=True, health=200, MainPID=owner.pid,
        kfd=sorted(kfd), lock_holders=sorted(holders), all_owned=True,
        production_files_unchanged=checked_files, production_environment_exact=True,
        mapped_original_binaries=binaries)
    target = Path(__file__).parent / 'local-evidence' / ('restoration-' + args.revision + '.json')
    if target.exists():
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        target = target.with_stem(target.stem + '-' + stamp)
    with target.open('x') as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
