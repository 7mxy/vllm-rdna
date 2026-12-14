"""Same two prompts, natural 64-token output; stream timing isolates TTFT."""
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request

HERE = Path(__file__).resolve().parent
FIXTURE = HERE.parent / 'claude-performance/boundary43-orchard-fixture-r1.json'


def main():
    out = Path(os.environ['ARM_OUT'])
    fixture = json.loads(FIXTURE.read_text())
    assert len(fixture['token_ids']) == 58996
    payload = dict(model='dsv4-flash', prompt=fixture['token_ids'], temperature=0,
        max_tokens=64, stream=True, stream_options={'include_usage': True}, logprobs=20, seed=0)
    payload_hash = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    results = []
    for index in range(2):
        manifest = json.loads((HERE / ('capture-manifest-%d.json' % index)).read_text())
        temporary = HERE / 'active-manifest.new'
        temporary.write_text(json.dumps(manifest))
        temporary.replace(HERE / 'active-manifest.json')
        req = urllib.request.Request('http://127.0.0.1:18321/v1/completions',
            data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json',
            'X-Request-Id': 'firstdiv-%d' % index})
        before, started = time.monotonic(), time.time()
        frames, text, first_time, first_lp, usage, finish = [], '', None, None, None, None
        with urllib.request.urlopen(req, timeout=800) as response:
            for line in response:
                if not line.startswith(b'data: '):
                    continue
                value = line[6:].strip()
                if value == b'[DONE]':
                    break
                item = json.loads(value)
                frames.append(item)
                if item.get('usage'):
                    usage = item['usage']
                for choice in item.get('choices', []):
                    fragment = choice.get('text', '')
                    lp = choice.get('logprobs')
                    if first_time is None and (fragment or (lp and lp.get('tokens'))):
                        first_time, first_lp = time.monotonic(), lp
                    text += fragment
                    finish = choice.get('finish_reason') or finish
        assert first_time is not None and usage and usage['prompt_tokens'] == 58996
        row = dict(request=index, started=started, ended=time.time(), payload_sha256=payload_hash,
            ttft_seconds=first_time - before, total_seconds=time.monotonic() - before,
            expected_code=fixture['expected_code'], expected_code_present=fixture['expected_code'] in text,
            exact_code=text.strip() == fixture['expected_code'],
            response=dict(choices=[dict(text=text, logprobs=first_lp, finish_reason=finish)], usage=usage))
        (out / ('request-%d.json' % index)).write_text(json.dumps(row, indent=2))
        (out / ('request-%d-stream.json' % index)).write_text(json.dumps(frames))
        results.append(row)
        print(json.dumps(dict(request=index, ttft_seconds=row['ttft_seconds'],
            total_seconds=row['total_seconds'], text=text, expected_code_present=row['expected_code_present'])), flush=True)
    summary = dict(requests=2, same_payload=True, prompt_tokens=58996,
        expected_code=fixture['expected_code'], recovered=[r['expected_code_present'] for r in results],
        ttft_seconds=[r['ttft_seconds'] for r in results], qualification=False)
    (out / 'pair-summary.json').write_text(json.dumps(summary, indent=2))
    # Retrieval is reported separately; a failure must not prevent the paired captures.
    if not all(summary['recovered']):
        (HERE / 'inactive-after-validation.json').write_text(json.dumps(dict(
            active=False, canonical_prefill='0', reason='Retrieval failed; experimental configuration reverted, C2 unchanged')))


if __name__ == '__main__':
    main()
