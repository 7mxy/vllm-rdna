"""CPU/API-only draft-width identity and strict short-output equality smoke gate.

Records a repeated d3 control, or checks a candidate against that frozen control.
This is an early rejection gate, not a replacement for the 59K/teacher-force gates.
"""
import argparse
import json
from pathlib import Path
import re
import struct
import urllib.request

from vram_snapshot import snapshot

PROMPT = ('Write a Python function to parse a CSV row with quoted fields. '
          'Return code and a short explanation.\n')


def get(base, path):
    with urllib.request.urlopen(base + path, timeout=30) as response:
        return response.read().decode()


def metrics(text):
    values, positions = {}, {}
    for line in text.splitlines():
        if line.startswith('#'):
            continue
        match = re.fullmatch(r'(vllm:spec_decode_[a-z_]+_total)(?:\{([^}]*)\})?\s+([0-9.eE+-]+)', line)
        if not match:
            continue
        name, labels, raw = match.groups()
        value = float(raw)
        values[name] = values.get(name, 0.0) + value
        if name == 'vllm:spec_decode_num_accepted_tokens_per_pos_total':
            position = re.search(r'(?:^|,)position="(\d+)"', labels or '')
            if position:
                index = int(position.group(1))
                positions[index] = positions.get(index, 0.0) + value
    return dict(counters=values, positions=positions)


def complete(base):
    body = dict(model='dsv4-flash', prompt=PROMPT, max_tokens=128, temperature=0,
                return_token_ids=True, logprobs=1)
    req = urllib.request.Request(base + '/v1/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=180) as response:
        result = json.load(response)
    choice = result['choices'][0]
    ids = choice.get('token_ids')
    probabilities = (choice.get('logprobs') or {}).get('token_logprobs')
    if not ids or not probabilities or len(ids) != len(probabilities) or any(p is None for p in probabilities):
        raise RuntimeError('Missing token IDs or scored token logprobs; do not weaken the equality gate')
    return dict(prompt=PROMPT, token_ids=ids, text=choice.get('text'), finish=choice.get('finish_reason'),
                logprobs=probabilities, logprob_f32_hex=[struct.pack('!f', p).hex() for p in probabilities], usage=result['usage'])


def run(base, width, reference=None):
    before = metrics(get(base, '/metrics'))
    if set(before['positions']) != set(range(width)):
        raise RuntimeError(f'Draft position metrics do not confirm width {width}: {before["positions"]}')
    first = complete(base)
    second = complete(base)
    after = metrics(get(base, '/metrics'))
    repeated = dict(token_ids=first['token_ids'] == second['token_ids'],
                    logprob_bits=first['logprob_f32_hex'] == second['logprob_f32_hex'])
    equality = None
    if reference:
        control = json.loads(reference.read_text())['completion']
        assert control['prompt'] == PROMPT
        equality = dict(token_ids=control['token_ids'] == first['token_ids'],
                        logprob_bits=control['logprob_f32_hex'] == first['logprob_f32_hex'])
    delta = {name: value - before['counters'].get(name, 0.0) for name, value in after['counters'].items()}
    per_position = {str(pos): value - before['positions'].get(pos, 0.0) for pos, value in after['positions'].items()}
    if any(v < 0 for v in delta.values()) or any(v < 0 for v in per_position.values()):
        raise RuntimeError('Metric counters reset during the smoke')
    passed = all(repeated.values()) and (equality is None or all(equality.values()))
    return dict(width=width, passed=passed, repeated_equality=repeated, reference_equality=equality, vram=snapshot(),
                completion=first, repeated_completion_if_different=None if all(repeated.values()) else second,
                metric_delta=delta, accepted_by_position_delta=per_position,
                metric_caveat='Exporter counters can lag request completion; use as diagnostics, not exact per-request totals.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('base')
    parser.add_argument('out', type=Path)
    parser.add_argument('--width', type=int, required=True, choices=(3, 5))
    parser.add_argument('--reference', type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError('Preserve prior draft smoke evidence')
    try:
        result = run(args.base, args.width, args.reference)
    except Exception as error:
        result = dict(width=args.width, passed=False, error=repr(error))
    with args.out.open('x') as stream:
        json.dump(result, stream, indent=2)
    print('DRAFT_WIDTH_SMOKE', json.dumps({k: v for k, v in result.items() if k != 'completion'}), flush=True)
    raise SystemExit(0 if result['passed'] else 1)
