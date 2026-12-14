"""Prepare an isolated established-procedure window; this script does NOT execute it."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import shutil

ROOT = Path('/opt/deepseek-v41/rebase-evidence')
IMPL = ROOT/'performance-implementation-20261129'
ARM = Path('/opt/deepseek-v41/kernels/kp_v41/arm0')
PYTHON = ROOT/'venv/bin/python'


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f'Procedure anchor changed: {old}')
    return source.replace(old, new, 1)


def render_harness(source, root):
    source = replace_once(source, 'set -uo pipefail\n', f'set -uo pipefail\nMODEL_LOG={root}/candidate-serve.log\n')
    if '$A/out/serve.log' not in source:
        raise ValueError('Expected established model-log references')
    source = source.replace('$A/out/serve.log', '$MODEL_LOG')
    source = replace_once(source,
        '  [ -n "$OWN_SERVER_PID" ] && rm -f "/dev/shm/kp-a2a-v41arm0-$OWN_SERVER_PID" 2>/dev/null',
        '  [ "$n" = 0 ] && flock --nonblock "$LOCK" true || { log "[restore] another GPU owner remains; refuse cleanup/start"; return 2; }\n'
        '  if [ -n "$OWN_SERVER_PID" ]; then\n'
        '    f="/dev/shm/kp-a2a-v41arm0-$OWN_SERVER_PID"\n'
        '    [ ! -e "$f" ] || fuser -s "$f" 2>/dev/null || rm -f -- "$f"\n'
        '  fi')
    source = replace_once(source,
        '  for f in /dev/shm/kp-v41-epool-* /dev/shm/kp-v41-xchg-* /dev/shm/kp-v41-dmaar-*; do\n'
        '    [ -e "$f" ] || continue\n'
        '    fuser -s "$f" 2>/dev/null || rm -f "$f"\n'
        '  done',
        '  if [ -n "$OWN_SERVER_PID" ]; then\n'
        '    for f in /dev/shm/kp-v41-*-v41arm0-"$OWN_SERVER_PID"*; do\n'
        '      [ -e "$f" ] || continue\n'
        '      [[ "$f" =~ -${OWN_SERVER_PID}(-|$) ]] || continue\n'
        '      fuser -s "$f" 2>/dev/null || rm -f -- "$f"\n'
        '    done\n'
        '  fi')
    source = replace_once(source,
        '--property=KillMode=control-group --property=TimeoutStopSec=45s --property=RuntimeMaxSec=7200',
        '--property=KillMode=control-group --property=TimeoutStopSec=45s --property=RuntimeMaxSec=2700 --property=LimitFSIZE=infinity --property=LimitMEMLOCK=infinity')
    source = replace_once(source, 'snap\nif [ -n "${PREBOOT_KERNEL_DRIVER:',
        f'snap\n/usr/bin/flock --nonblock "$LOCK" /bin/bash {ROOT}/prod/cand3_shm_precheck.sh || exit 8\nif [ -n "${{PREBOOT_KERNEL_DRIVER:')
    source = replace_once(source, '  avail=$(awk',
        '  [ ! -f "$MODEL_LOG" ] || [ "$(stat -c %s "$MODEL_LOG")" -lt 268435456 ] || { log "[win] owned model log exceeds256MiB"; exit 8; }\n  avail=$(awk')
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root/'state').mkdir()
    (root/'logs').mkdir()
    (root/'tools').mkdir()
    for name in ('prefix_probe.py', 'chat_measure.py', 'sustained_measure.py'):
        text = (IMPL/name).read_text()
        if name == 'sustained_measure.py':
            text = replace_once(text, "ROOT/'decode-balance-ab-20261129/live_performance.py'",
                                "Path(__file__).resolve().parent/'live_performance.py'")
        (root/'tools'/name).write_text(text)
    shutil.copy2(ROOT/'decode-balance-ab-20261129/live_performance.py', root/'tools/live_performance.py')
    shutil.copy2(IMPL/'window_restore.py', root/'restore_guard.py')
    unit = 'dsv41-'+root.name.lower()+'.service'
    production_files = [ROOT/'prod/serve_v41_prod_cand3.sh', Path('/opt/deepseek-v41/host/.config/systemd/user/dsv4-c2.service')]
    production_files += sorted(Path('/opt/deepseek-v41/host/.config/systemd/user/dsv4-c2.service.d').glob('*.conf'))
    hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in production_files}
    for path in (ROOT/'vllm-rdna/vllm/models/deepseek_v41').rglob('*.py'):
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    hook_entry = ARM/'hook/sitecustomize.py'
    hashes[str(hook_entry)] = hashlib.sha256(hook_entry.read_bytes()).hexdigest()
    seal = json.loads((IMPL/'P1-reviewfix-seal-001/manifest.json').read_text())
    for entry in seal['snapshots']:
        path = entry['path']
        server_source = path.startswith(str(ARM.parent)+'/kp') or path.startswith(str(ROOT/'vllm-rdna/vllm')+'/')
        if server_source:
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != entry['sha256']:
                raise RuntimeError(f'Server source changed since pre-window seal: {path}')
            hashes[path] = entry['sha256']
    for library in seal['custom_libraries']:
        if hashlib.sha256(Path(library['path']).read_bytes()).hexdigest() != library['sha256']:
            raise RuntimeError(f'Mapped library changed since seal: {library["path"]}')
        hashes[library['path']] = library['sha256']
    owner = dict(controller_unit=unit, production_file_hashes=hashes,
        created_utc=datetime.now(timezone.utc).isoformat(),
        authorization='Direct14:16:59Z carry on following the explicit guarded C2 test-and-restore boundary; diagnostic only, no promotion.')
    (root/'owner.json').write_text(json.dumps(owner, indent=2)+'\n')
    base = (ARM/'serve_v41_iq_034.sh').read_text()
    local_base = replace_once(base, 'LOG=$A/out/serve.log;', f'LOG={root}/candidate-serve.log;')
    (root/'serve_base.sh').write_text(local_base)
    candidate_source = (IMPL/'P1-prefix-staged-001/serve_prefix_candidate.sh').read_text()
    candidate = replace_once(candidate_source, 'exec bash $K/arm0/serve_v41_iq_034.sh', f'exec bash {root}/serve_base.sh')
    (root/'serve_candidate.sh').write_text(candidate)
    original_harness = (ARM/'window_tune.sh').read_text()
    harness = render_harness(original_harness, root)
    (root/'window.sh').write_text(harness)
    driver = f'''import json,sys
from pathlib import Path
sys.path.insert(0,{str(root/'tools')!r})
import prefix_probe
if sys.argv[1] != 'http://127.0.0.1:18321':
    raise SystemExit('Refuse unexpected candidate endpoint')
output=Path(sys.argv[2])
sys.argv=['prefix_probe.py','--out',{str(root/'probe')!r},'--base','http://127.0.0.1:18321','--expect-prefix','on','--reference',{str(IMPL/'P1-prefix-control-001/result.json')!r}]
prefix_probe.main()
result=json.loads(Path({str(root/'probe/result.json')!r}).read_text())
output.write_text(json.dumps(result,indent=2)+'\\n')
if result.get('state')!='complete' or result.get('numerical_smoke_gate')!='pass' or result.get('numerical_comparison_count')!=12 or not result.get('reuse_observed'):
    raise SystemExit('Prefix candidate failed numerical/reuse smoke gate; restore, no speed claim')
'''
    (root/'driver.py').write_text(driver)
    environment = dict(ARM='P1-prefix-smoke', SERVE=str(root/'serve_candidate.sh'),
        DSV41_CANDIDATE_WINDOW='P1-prefix-smoke-001', PORT='18321', OFFLOAD_GB='0', NO_EAGER='1',
        CORRECTNESS_DRIVER=str(root/'driver.py'), CORRECTNESS_TIMEOUT='600', BOOT_ITERS='180',
        MIN_AVAIL_GB='8', PROD_RESTORE_WAIT='2700',
        V41_OWNER_STATE_DIR=str(root/'state'), V41_WINDOW_OWNER=unit)
    # Established harness prefixes SERVE with ARM, so use an explicit relative path.
    import os
    environment['SERVE'] = os.path.relpath(root/'serve_candidate.sh', ARM)
    (root/'environment.json').write_text(json.dumps(environment, indent=2)+'\n')
    execute = f'''#!/bin/bash
set -euo pipefail
export {" ".join(key+'='+json.dumps(value) for key,value in environment.items())}
exec /bin/bash {root}/window.sh
'''
    (root/'execute.sh').write_text(execute)
    commands = [str(root/'execute.sh'), str(root/'window.sh'), str(root/'serve_base.sh'), str(root/'serve_candidate.sh')]
    for filename in commands:
        subprocess.run(['bash', '-n', filename], check=True)
    compile(driver, str(root/'driver.py'), 'exec')
    (root/'manifest.json').write_text(json.dumps(dict(status='prepared_not_run', phase='P1',
        controller_unit=unit, candidate='prefix-on smoke only',
        production_file_hashes=hashes,
        established_harness_sha256=hashlib.sha256(original_harness.encode()).hexdigest(),
        isolated_harness_sha256=hashlib.sha256(harness.encode()).hexdigest(),
        changes=['Owned candidate logs instead of truncating production serve.log',
                 'Pinned copies of HTTP/probe clients and independent restore guard in this run directory',
                 'Production-equivalent unlimited FSIZE/MEMLOCK for shared expert pools',
                 '45-minute model-unit cap,30-minute health boot budget,10-minute correctness cap',
                 'Existing shared-memory precheck under GPU lock before candidate boot',
                 'Restoration refuses another GPU owner and only cleans this candidate MainPID shared-memory key',
                 'Independent controller ExecStopPost restoration/health/worker/smoke guard'],
        production_changed=False, gpu_started=False, promotion=False), indent=2)+'\n')
    (root/'rollback.md').write_text('''# P1 authorized test-window rollback

No production unit/drop-ins or live-imported hooks/libraries are changed by this
prepared window. Original production-file hashes are in owner.json/manifest.json.
The established window EXIT trap stops only its owned model unit and restores
the existing candidate3 service. An independent controller ExecStopPost runs
window_restore.py, validates unchanged production assets and verifies health200,
four workers, prefix-off/original context settings and a smoke completion.

If the window is aborted, stop only the named controller unit recorded in
owner.json; its candidate BindsTo the controller and restoration runs on exit.
Do not kill processes by name/port, clear held shared memory or force a V4 fallback.
If another GPU owner appears, never interrupt it; record the recovery blocker.
Controller bounds must not truncate restoration. No candidate is promoted, even
if the smoke probe passes. Preserve state/out-dir, logs, result and restore proof.
''')
    print(f'Prepared {root}; shell and Python syntax PASS; NO runtime action executed')


if __name__ == '__main__':
    main()
