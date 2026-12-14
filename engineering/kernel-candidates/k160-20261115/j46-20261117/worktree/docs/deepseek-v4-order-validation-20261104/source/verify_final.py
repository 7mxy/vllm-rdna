"""Independent post-run health/ownership/source proof and next-divergence certificate."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import urllib.request

import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'kilo-fair-prefill'))
from fingerprint import collect, sha
from launcher_guard import lock_holders


def payload(header_path, header, component):
    item = header['arrays'][component]
    raw = (header_path.parent / item['file']).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == item['sha256']
    return raw


def main():
    analysis = json.loads((HERE / 'analysis.json').read_text())
    first = analysis['first_effective_difference']
    assert (first['layer'], first['position'], first['rank'], first['tensor']) == (8, 15658, 3, 'membership')
    paths = [Path(first['left_header']), Path(first['right_header'])]
    headers = [json.loads(path.read_text()) for path in paths]
    x, y = headers
    assert x['positions'] == y['positions'] and x['score_starts'] == y['score_starts'] and x['score_ends'] == y['score_ends']
    row = x['positions'].index(15658)
    next_case = dict(layer=8, position=15658, rank=3, chunk_start=15360,
        q_identical=False, weights_identical=False, scores_identical=False,
        k_identical=x['k_sha256'] == y['k_sha256'],
        k_scale_identical=x['k_scale_sha256'] == y['k_scale_sha256'])
    for name in ('q', 'weights', 'scores', 'membership', 'selection'):
        left, right = [payload(path, h, name) for path, h in zip(paths, headers)]
        next_case[name + '_identical'] = left[row * 32:(row + 1) * 32] == right[row * 32:(row + 1) * 32]
    assert all(next_case[name + '_identical'] for name in ('q', 'weights', 'scores', 'k', 'k_scale'))
    assert not next_case['membership_identical']
    next_case.update(classification='Identical selector inputs and scores, different selected membership',
        cutoff_tie_cause_proven=False, followup_launched=False)
    (HERE / 'next-divergence-certificate.json').write_text(json.dumps(next_case, indent=2))
    original = [target for target in analysis['targets'] if target['position'] == 2051]
    assert len(original) == 4 and all(target['attention_operands_identical'] and
        target['mqa_out_identical'] and target['consumed_order_identical'] for target in original)
    (HERE / 'original-boundary-certificate.json').write_text(json.dumps(dict(
        layer=2, position=2051, order_correction_locally_validated=True, ranks=original,
        scope='Same-process paired diagnostic only; not full model or retrieval qualification'), indent=2))
    response = subprocess.run(['systemctl', '--user', 'show', 'dsv4-c2.service'], capture_output=True,
        text=True, check=True, timeout=10)
    state = dict(line.split('=', 1) for line in response.stdout.splitlines() if '=' in line)
    with urllib.request.urlopen('http://127.0.0.1:18320/health', timeout=5) as health:
        assert health.status == 200
    assert state['ActiveState'] == 'active' and state['FragmentPath'] == '<HOME>/.config/systemd/user/dsv4-c2.service'
    assert '<ROCM_ENV>/phase-c2/serve_c2.sh' in state['ExecStart']
    parent = psutil.Process(int(state['MainPID']))
    owned = {parent.pid, *(p.pid for p in parent.children(recursive=True))}
    kfd = {int(path.name) for path in Path('/sys/class/kfd/kfd/proc').iterdir()}
    holders = set(lock_holders(Path('/proc/locks').read_text(), Path('/tmp/dsv4-v620-performance.lock').stat()))
    assert kfd and kfd <= owned and holders and holders <= owned
    shutdown = subprocess.run(['shutdown', '--show'], capture_output=True, text=True, timeout=10)
    pending = (shutdown.stdout + shutdown.stderr).strip()
    assert pending == 'No scheduled shutdown.'
    q = json.loads((HERE / 'queue-order.json').read_text())
    integrity = []
    for locator in q['experiments'][0]['source_seals']:
        s = json.loads(Path(locator).read_text())
        assert collect(Path(s['source'])) == s['files']
        integrity.append(dict(source=s['source'], files=len(s['files']), unchanged=True))
    assert all(sha(Path(path)) == expected for path, expected in q['experiments'][0]['files'].items())
    handoff = json.loads((HERE / 'boundary43-c2-handoff-order20261104/result.json').read_text())
    elapsed = (datetime.datetime.fromisoformat(handoff['end_utc']) - datetime.datetime.fromisoformat(handoff['start_utc'])).total_seconds()
    assert elapsed < 2700 and handoff['c2_restored']['health'] == 200
    result = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), health=200,
        active_state='active', main_pid=parent.pid, owned=sorted(owned), kfd=sorted(kfd),
        lock_holders=sorted(holders), ownership_verified=True, pending_shutdown=pending,
        source_integrity=integrity, dependency_seals_unchanged=True,
        experiment_and_restore_seconds=elapsed, budget_seconds=2700)
    (HERE / 'final-restoration-verification.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(dict(restoration=result, next_divergence=next_case), indent=2))


if __name__ == '__main__':
    main()
