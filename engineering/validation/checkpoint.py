"""Create a bounded read-only control snapshot; never changes a live service."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import urllib.request

ROOT = Path('/opt/deepseek-v41/rebase-evidence')
HOOKS = Path('/opt/deepseek-v41/kernels/kp_v41')
UNIT = Path('/opt/deepseek-v41/host/.config/systemd/user/dsv4-c2.service')
MAX_SNAPSHOT = 4 * 1024**2
MAX_TOTAL = 128 * 1024**2


def command(args):
    proc = subprocess.run(args, capture_output=True, text=True, timeout=30)
    return dict(argv=args, exit_code=proc.returncode,
                stdout=proc.stdout, stderr=proc.stderr)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(1024**2), b''):
            h.update(data)
    return h.hexdigest()


def snapshot(path, destination, budget):
    stat = path.stat()
    if stat.st_size > MAX_SNAPSHOT or budget + stat.st_size > MAX_TOTAL:
        raise RuntimeError(f'Snapshot size guard: {path}')
    entry = dict(path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                 sha256=digest(path))
    target = destination / str(path).lstrip('/')
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, target)
    if digest(target) != entry['sha256'] or digest(path) != entry['sha256']:
        raise RuntimeError(f'Concurrent modification during snapshot: {path}')
    entry['snapshot'] = str(target.relative_to(destination.parent))
    return entry


def http(path):
    with urllib.request.urlopen('http://127.0.0.1:18320' + path, timeout=10) as response:
        return dict(status=response.status, body=response.read().decode())


def collect(out):
    out.mkdir(parents=True, exist_ok=False)
    if shutil.disk_usage(out).free < 10 * 1024**3:
        raise RuntimeError('Less than 10 GiB free for checkpoint')
    service = command(['systemctl', '--user', 'show', 'dsv4-c2',
                       '-p', 'ActiveState', '-p', 'SubState', '-p', 'MainPID',
                       '-p', 'ExecMainStartTimestamp', '-p', 'ControlGroup',
                       '-p', 'LimitFSIZE', '-p', 'LimitMEMLOCK', '-p', 'DropInPaths'])
    if service['exit_code']:
        raise RuntimeError('Cannot inspect production service')
    fields = dict(line.split('=', 1) for line in service['stdout'].splitlines() if '=' in line)
    if fields.get('ActiveState') != 'active':
        raise RuntimeError('Production is not active; no measurement admission')
    status = http('/health')
    metrics = http('/metrics')
    paths = [UNIT, *sorted(UNIT.with_name(UNIT.name + '.d').glob('*.conf')),
             ROOT/'prod/serve_v41_prod_cand3.sh', ROOT/'prod/cand3_shm_precheck.sh',
             HOOKS/'arm0/serve_v41_iq_034.sh', HOOKS/'arm0/window_tune.sh',
             HOOKS/'arm0/hook/sitecustomize.py', HOOKS/'arm0/tools/window_env.py',
             ROOT/'plans/PERFORMANCE-CONTINUATION-PLAN-2026-11-29.md',
             ROOT/'plans/performance-continuation-state.json']
    paths += sorted(HOOKS.glob('kp*.py'))
    paths += sorted((ROOT/'decode-balance-ab-20261129').glob('*.py'))
    paths += sorted(Path(__file__).resolve().parent.glob('*.py'))
    paths += [ROOT/'vllm-rdna/vllm/models/deepseek_v41/attention.py',
              ROOT/'vllm-rdna/vllm/models/deepseek_v41/amd/dspark.py',
              ROOT/'vllm-rdna/vllm/model_executor/layers/fused_moe/runner/moe_runner.py']
    model = Path('/opt/deepseek-v41/model-storage/models/V41-IQ2XS-hybrid-local')
    paths += [model/'config.json', model/'kp_iq_manifest.json']
    records = []
    total = 0
    for path in dict.fromkeys(paths):
        entry = snapshot(path, out/'snapshots', total)
        records.append(entry)
        total += entry['bytes']
    gpu_clients = []
    custom_libraries = set()
    for directory in sorted(Path('/sys/class/kfd/kfd/proc').glob('[0-9]*')):
        pid = directory.name
        cgroup = Path(f'/proc/{pid}/cgroup').read_text()
        owned = any(line.endswith(':' + fields['ControlGroup']) for line in cgroup.splitlines())
        client = dict(pid=int(pid), in_production_cgroup=owned, cgroup=cgroup)
        gpu_clients.append(client)
        if owned:
            for line in Path(f'/proc/{pid}/maps').read_text().splitlines():
                parts = line.split(None, 5)
                if len(parts) == 6 and parts[5].endswith('.so') and parts[5].startswith('/opt/deepseek-v41/archive/'):
                    if '/site-packages/' not in parts[5]:
                        custom_libraries.add(parts[5])
    libraries = []
    for name in sorted(custom_libraries):
        path = Path(name)
        libraries.append(dict(path=name, sha256=digest(path), bytes=path.stat().st_size,
                              mtime_ns=path.stat().st_mtime_ns, snapshot=False))
    git = {}
    for repo in (HOOKS, ROOT/'vllm-rdna'):
        git[str(repo)] = {}
        for name, args in [('head', ['rev-parse', 'HEAD']),
                           ('status', ['status', '--short']),
                           ('diff', ['diff', '--no-ext-diff']),
                           ('diff_cached', ['diff', '--cached', '--no-ext-diff'])]:
            value = command(['git', '-C', str(repo), *args])
            if len(value['stdout'].encode()) > 32 * 1024**2:
                raise RuntimeError('Git diff exceeds checkpoint size budget')
            git[str(repo)][name] = value
    service_after = command(service['argv'])
    if service_after['stdout'] != service['stdout']:
        raise RuntimeError('Production service changed while snapshotting')
    (out/'metrics-before.txt').write_text(metrics['body'])
    manifest = dict(schema_version=1, phase='P0', run_id=out.name,
                    created_utc=datetime.now(timezone.utc).isoformat(),
                    hypothesis='Seal configuration/source provenance before measurement; no runtime change.',
                    production_changed=False, service=service, health=status,
                    snapshots=records, snapshot_bytes=total, custom_libraries=libraries,
                    gpu_clients=gpu_clients, git=git,
                    provenance_limitations=[
                        'Snapshots identify current files on disk, not previously imported Python objects in live workers.',
                        'Model weights are referenced by existing configuration/manifest; bulk weight payloads were not reread/hashed.',
                        'Custom library hashes are on-disk files referenced by production process mappings, not dumps of mapped pages.',
                        'No raw environment or credentials copied.'],
                    unauthorized_gpu_clients=any(not c['in_production_cgroup'] for c in gpu_clients))
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    (out/'result.json').write_text(json.dumps(dict(status='complete', gate='control_snapshot',
        production_changed=False, inference_qualification='not_run', manifest='manifest.json'), indent=2)+'\n')
    (out/'handoff.json').write_text(json.dumps(dict(objective_complete=False,
        phase='P0', active_run=None, production_changed=False,
        next_action='Implement/test bounded sustained-refill measurement with chunk-gap timelines; inspect live traffic before admission.',
        blocker=None), indent=2)+'\n')
    (out/'rollback.md').write_text('''# P0 control snapshot rollback

No live configuration, source, kernel, weights or service state was changed.
Rollback for this checkpoint is therefore **no runtime action**.

Do not copy these source snapshots over a running worker or restore old V4 drop-ins.
The manifest identifies each original and snapshot path plus SHA-256. If a later
authorized candidate changes an asset, restore only that candidate's owned paths
using its own pre-change checkpoint, after checking for intervening changes.

For an HTTP-only benchmark: stop its owned client process to prevent new requests;
verify existing requests drain and `/health` returns 200. Never kill the production
service or other clients as benchmark cleanup. Client disconnection is not proof
that server requests have drained.

Any later production restart or rollback needs its applicable authorization,
exclusive ownership, drain/run/restore safeguards and independent health plus
completion checks. This snapshot is not permission for such a restart.
''')
    print(json.dumps(dict(out=str(out), status='complete', snapshots=len(records),
                          snapshot_bytes=total, mapped_custom_libraries=len(libraries),
                          gpu_clients=gpu_clients, production_changed=False), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    collect(args.out.resolve())
