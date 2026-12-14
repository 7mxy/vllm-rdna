"""Preserve a confirmed failed production boot and release stale start-post only.

No new restore controller, source/configuration change or experimental GPU arm.
The existing authorized controller remains responsible for restarting candidate3.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import urllib.request

ROOT = Path('/opt/deepseek-v41/rebase-evidence/performance-implementation-20261129/P1-window-002')


def fields(unit):
    raw = subprocess.check_output(['systemctl', '--user', 'show', unit,
        '-p', 'MainPID', '-p', 'ActiveState', '-p', 'SubState', '-p', 'ExecMainCode',
        '-p', 'ExecMainStatus', '-p', 'ExecMainStartTimestamp', '-p', 'ControlGroup'], text=True)
    return dict(line.split('=', 1) for line in raw.splitlines() if '=' in line)


def failed(state):
    return (state.get('MainPID') == '0' and state.get('ExecMainCode') == '1'
            and state.get('ExecMainStatus') == '1' and state.get('ActiveState') == 'activating'
            and state.get('SubState') == 'start-post')


def main():
    owner = fields('dsv41-p1-window-002.service')
    before = fields('dsv4-c2')
    if owner.get('MainPID') != '3658000' or owner.get('ActiveState') != 'active' or not failed(before):
        raise RuntimeError('Refusing: original controller or confirmed failed startup state changed')
    try:
        with urllib.request.urlopen('http://127.0.0.1:18320/health', timeout=3):
            raise RuntimeError('Refusing to interrupt a healthy service')
    except OSError:
        pass
    out = ROOT/'recovery-first-failure-001'
    out.mkdir(exist_ok=False)
    source = Path('/opt/deepseek-v41/kernels/kp_v41/arm0/out/serve.log')
    if source.stat().st_size > 256*1024**2:
        raise RuntimeError('Failure log exceeds256MiB preservation budget')
    shutil.copy2(source, out/'serve.log')
    report = dict(status='captured', utc=datetime.now(timezone.utc).isoformat(), service=before,
        controller=owner, log_sha256=hashlib.sha256((out/'serve.log').read_bytes()).hexdigest(),
        production_configuration_changed=False,
        action='Stop only confirmed failed dsv4-c2 startup state; existing controller restarts original service.')
    (out/'intervention.json').write_text(json.dumps(report, indent=2)+'\n')
    (out/'rollback.md').write_text('''# Failed-restoration startup-state intervention

No configuration, kernel, weights or source changed. The main process had exited1;
only its stale start-post health helper was released. The existing window owner
remains responsible for starting the unchanged candidate3 service. Do not launch
a second controller or experiment, change drop-ins, or force a V4 rollback. Preserve
this log before any retry overwrites the production launcher log.
''')
    if fields('dsv4-c2') != before:
        raise RuntimeError('Failed service changed while preserving log; no stop issued')
    result = subprocess.run(['systemctl', '--user', 'stop', 'dsv4-c2'],
                            capture_output=True, text=True, timeout=150)
    report.update(status='failed_startup_released' if result.returncode == 0 else 'release_failed',
                  stop_returncode=result.returncode, stop_stderr=result.stderr,
                  after=fields('dsv4-c2'))
    (out/'intervention.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))
    if result.returncode:
        raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
