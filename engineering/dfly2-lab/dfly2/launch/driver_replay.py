"""Guard-owned serial parity + isolated, matched 640-token DFly2 request."""

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.request

from safetensors import safe_open


BASE, RESULT = sys.argv[1], Path(sys.argv[2])
OUT = RESULT.parent
P = Path('/opt/deepseek-v41/rebase-evidence/performance-implementation-20261129')


def fetch(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(BASE + path, data,
                                    {'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=900) as response:
        return response.read()


def metrics(label):
    text = fetch('/metrics').decode()
    (OUT / f'{label}.prom').write_text(text)
    values = {}
    for line in text.splitlines():
        if line.startswith('vllm:') and not line.endswith('NaN'):
            name, value = line.rsplit(' ', 1)
            values[name] = float(value)
    return values


def total(values, prefix):
    return sum(v for k, v in values.items() if k.startswith(prefix + '{'))


result = dict(started=datetime.now(timezone.utc).isoformat(), parity='PENDING')
RESULT.write_text(json.dumps(result, indent=2))
with (OUT / 'parity.log').open('w') as log:
    parity = subprocess.run([
        sys.executable, '-B', str(P / 'prefix_probe.py'), '--expect-prefix', 'on',
        '--base', BASE, '--out', str(OUT / 'parity'),
        '--reference', str(P / 'P1-prefix-control-001/result.json')],
        stdout=log, stderr=subprocess.STDOUT, timeout=900)
report = json.loads((OUT / 'parity/result.json').read_text())
result['parity'] = 'PASS' if parity.returncode == 0 and report['numerical_smoke_gate'] == 'pass' else 'FAIL'
RESULT.write_text(json.dumps(result, indent=2))

unit = (OUT / 'unit.log').read_text()
match = re.search(r'^DFLY2_PHASE2_RUN=(.+)$', unit, re.M)
if not match:
    raise RuntimeError('missing guard-owned lab run identity')
run = Path(match.group(1))
replay = run / 'replay'
if not replay.is_dir():
    raise RuntimeError('replay directory was not prepared by pinned launcher')

sample = Path('/opt/deepseek-v41/dfly2-data/samples/p00.safetensors')
with safe_open(sample, framework='numpy') as handle:
    prompt_len = int(handle.get_tensor('prompt_len').reshape(-1)[0])
    ids = handle.get_tensor('input_ids').tolist()
before = metrics('matched-before')
if total(before, 'vllm:num_requests_running') or total(before, 'vllm:num_requests_waiting'):
    raise RuntimeError('not idle before matched request')
body = dict(model='dsv4-flash', prompt=ids[:prompt_len], max_tokens=640,
            temperature=0, seed=20261129, ignore_eos=True,
            return_token_ids=True, logprobs=20)
(OUT / 'matched-request.json').write_text(json.dumps(body))
marker = replay / 'armed'
marker.write_text('driver-owned matched request only\n')
try:
    start = time.monotonic()
    response = json.loads(fetch('/v1/completions', body))
    elapsed = time.monotonic() - start
finally:
    marker.unlink(missing_ok=True)
(OUT / 'matched-response.json').write_text(json.dumps(response, indent=2))
# Frontend metrics are periodically delivered. Wait within this bounded test
# until the engine reports idle and the counters stop changing, not across
# unrelated requests. Both snapshots are preserved for auditing.
deadline = time.monotonic() + 15
previous = None
while True:
    after = metrics('matched-after')
    # Timestamp-valued/histogram metrics may change: compare decode counters.
    keys = ('vllm:spec_decode_num_drafts_total', 'vllm:spec_decode_num_draft_tokens_total',
            'vllm:spec_decode_num_accepted_tokens_total', 'vllm:generation_tokens_total')
    observed = tuple(total(after, key) for key in keys)
    idle = not (total(after, 'vllm:num_requests_running') or total(after, 'vllm:num_requests_waiting'))
    accounted = observed[3] - total(before, keys[3]) == response['usage']['completion_tokens']
    if idle and observed == previous and accounted:
        break
    if time.monotonic() >= deadline:
        raise RuntimeError('matched counters did not settle')
    previous = observed
    time.sleep(1)
delta = {key: total(after, key) - total(before, key) for key in keys}
per_pos = {}
for name, value in after.items():
    if name.startswith('vllm:spec_decode_num_accepted_tokens_per_pos_total{'):
        slot = re.search(r'position="(\d+)"', name).group(1)
        per_pos[slot] = value - before.get(name, 0)
result['matched'] = dict(seconds=elapsed, usage=response['usage'], counters=delta,
                         accepted_by_position=per_pos, sample=str(sample),
                         offline_prefix_token_ids_equal=response['choices'][0]['token_ids'][:len(ids)-prompt_len] == ids[prompt_len:],
                         replay_files=[str(p) for p in sorted(replay.glob('*.pt'))])
RESULT.write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2), flush=True)
sys.exit(0 if result['parity'] == 'PASS' else 6)
