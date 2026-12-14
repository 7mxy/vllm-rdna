"""Independent ExecStopPost guard for one owned V4.1 experiment window."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import time
import urllib.request


def command(args):
    result = subprocess.run(args, capture_output=True, text=True, timeout=150)
    return result.returncode, result.stdout.strip()


def http(path, body=None, timeout=15):
    request = urllib.request.Request('http://127.0.0.1:18320'+path,
        None if body is None else json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode()


def validate_unit(name, binds, expected_owner):
    return name.startswith('v41-arm-') and name.endswith('.service') and expected_owner in binds.split()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    root = args.run_dir.resolve()
    owner = json.loads((root/'owner.json').read_text())
    result = dict(started_utc=datetime.now(timezone.utc).isoformat(), status='running',
                  production_promoted=False, changed_production_files=False,
                  verify_only=args.verify_only)
    def save():
        filename = 'preflight-proof' if args.verify_only else 'restore-proof'
        tmp = root/(filename+'.tmp')
        tmp.write_text(json.dumps(result, indent=2)+'\n')
        tmp.replace(root/(filename+'.json'))
    save()
    try:
        if not args.verify_only and not (root/'state/prod-stopped').exists():
            result['status'] = 'not_stopped_no_restore_needed'
            return
        lock = open('/tmp/dsv41-prod-recovery.lock', 'a')
        lock_deadline = time.monotonic()+1100
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() > lock_deadline:
                    raise RuntimeError('Timed out waiting for serialized restoration')
                time.sleep(5)
        for filename, expected in owner['production_file_hashes'].items():
            actual = hashlib.sha256(Path(filename).read_bytes()).hexdigest()
            if actual != expected:
                raise RuntimeError(f'Production file changed by another writer: {filename}; do not overwrite it')
        unit_path = root/'state/model-unit'
        if unit_path.exists() and not args.verify_only:
            unit = unit_path.read_text().strip()
            code, binds = command(['systemctl', '--user', 'show', unit, '-p', 'BindsTo', '--value'])
            active, _ = command(['systemctl', '--user', 'is-active', '--quiet', unit])
            if active == 0:
                if code or not validate_unit(unit, binds, owner['controller_unit']):
                    raise RuntimeError('Refusing to stop unverified/non-owned model unit')
                code, _ = command(['systemctl', '--user', 'stop', unit])
                if code:
                    raise RuntimeError('Owned candidate unit did not stop')
        deadline = time.monotonic()+2700
        while time.monotonic() < deadline:
            try:
                http('/health')
                raw = http('/metrics')
                config = [line for line in raw.splitlines() if line.startswith('vllm:cache_config_info{')]
                if len(config) != 1 or 'enable_prefix_caching="False"' not in config[0]:
                    raise RuntimeError('Restored API does not expose expected prefix-off production configuration')
                cards = json.loads(http('/v1/models'))['data']
                if not any(card['id'] == 'dsv4-flash' and card.get('max_model_len') == 450560
                           and card.get('root') == '/opt/deepseek-v41/model-storage/models/V41-IQ2XS-hybrid-local' for card in cards):
                    raise RuntimeError('Restored context configuration differs from candidate3')
                _, cgroup = command(['systemctl', '--user', 'show', 'dsv4-c2', '-p', 'ControlGroup', '--value'])
                workers = []
                for directory in Path('/sys/class/kfd/kfd/proc').glob('[0-9]*'):
                    pid = directory.name
                    try:
                        if any(line.endswith(':'+cgroup) for line in Path(f'/proc/{pid}/cgroup').read_text().splitlines()):
                            if Path(f'/proc/{pid}/comm').read_text().startswith('VLLM::Worker'):
                                workers.append(int(pid))
                    except FileNotFoundError:
                        continue
                if len(workers) != 4:
                    raise RuntimeError(f'Expected four restored workers, got {workers}')
                smoke = json.loads(http('/v1/chat/completions', dict(model='dsv4-flash',
                    messages=[dict(role='user', content='What is 2+2? Reply only with the digit.')],
                    chat_template_kwargs={'thinking': False}, temperature=0, max_tokens=16, seed=20261129), timeout=60))
                text = smoke['choices'][0]['message'].get('content') or ''
                if '4' not in text:
                    raise RuntimeError(f'Restored smoke completion unexpected: {text!r}')
                result.update(status='current_production_verified_no_stop' if args.verify_only else 'restored_verified', worker_pids=workers,
                              smoke_response=smoke, health=200,
                              cache_config_metric=config[0], model_cards=cards)
                return
            except (OSError, TimeoutError, json.JSONDecodeError):
                if args.verify_only:
                    raise RuntimeError('Read-only preflight failed; refusing any start/stop/retry')
            _, status = command(['systemctl', '--user', 'is-active', 'dsv4-c2'])
            if status not in ('active', 'activating'):
                # Do not start against a different GPU owner. Never stop such owners.
                clients = list(Path('/sys/class/kfd/kfd/proc').glob('[0-9]*'))
                if not clients:
                    command(['systemctl', '--user', 'reset-failed', 'dsv4-c2'])
                    command(['systemctl', '--user', 'start', '--no-block', 'dsv4-c2'])
            time.sleep(15)
        raise RuntimeError('Production recovery exceeded45-minute guard budget; no automatic V4 fallback')
    except BaseException as error:
        result.update(status='failed', error=repr(error))
        raise
    finally:
        result['finished_utc'] = datetime.now(timezone.utc).isoformat()
        save()


if __name__ == '__main__':
    main()
