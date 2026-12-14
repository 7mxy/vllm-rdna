"""Run the concurrent long-context probe for several scenarios in one window gate.
Env KP_CC_SCENARIOS="2x200000;4x100000" (N x tokens-per-request); PROBE_BASE; ARM_OUT. Each scenario writes to
$ARM_OUT/cc-<N>x<T>/ and a summary goes to $ARM_OUT/kp-cc-summary.json. Never fails the gate on a miss: it records."""
import json, os, subprocess, sys, time
ROOT = '/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-recovery-20261027'
out = os.environ['ARM_OUT']
summary = []
for item in os.environ.get('KP_CC_SCENARIOS', '2x200000;4x100000').split(';'):
    item = item.strip()
    if item.lower().startswith('mix:'):
        # Heterogeneous load: "mix:50000,50000,50000,195000" (per-request token targets).
        mix = item.split(':', 1)[1].strip()
        sub = os.path.join(out, 'cc-mix-' + mix.replace(',', '_'))
        os.makedirs(sub, exist_ok=True)
        env = dict(os.environ, CC_MIX=mix, ARM_OUT=sub)
        env.pop('CC_NREQ', None); env.pop('CC_TARGET', None)
    else:
        n, target = item.lower().split('x')
        sub = os.path.join(out, 'cc-%sx%s' % (n, target))
        os.makedirs(sub, exist_ok=True)
        env = dict(os.environ, CC_NREQ=n, CC_TARGET=target, ARM_OUT=sub)
        env.pop('CC_MIX', None)
    started = time.time()
    with open(os.path.join(sub, 'probe.log'), 'w') as log:
        rc = subprocess.run([sys.executable, '-B', os.path.join(ROOT, 'ctx_concurrent_probe.py')], env=env, stdout=log,
                            stderr=subprocess.STDOUT, timeout=int(os.environ.get('KP_CC_TIMEOUT', '1700'))).returncode
    row = dict(scenario=item, rc=rc, wall_s=round(time.time() - started, 1), files=sorted(os.listdir(sub)))
    for name in row['files']:
        if name.endswith('.json'):
            try:
                row[name] = json.load(open(os.path.join(sub, name)))
            except Exception as exc:
                row[name] = repr(exc)
    summary.append(row)
    json.dump(summary, open(os.path.join(out, 'kp-cc-summary.json'), 'w'), indent=1)
    print('KP_CC', item, 'rc', rc, 'wall', row['wall_s'], flush=True)
    try:  # stop if the server died
        import urllib.request
        urllib.request.urlopen(os.environ.get('PROBE_BASE', 'http://127.0.0.1:18321') + '/health', timeout=5).close()
    except Exception as exc:
        print('KP_CC server unhealthy after', item, repr(exc), flush=True)
        break
