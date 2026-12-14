"""Exactly two identical natural 59K greedy requests to one already-owned process."""
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request

HERE = Path(__file__).resolve().parent
FIXTURE = HERE.parent / 'claude-performance/boundary43-orchard-fixture-r1.json'


def request(path, body, header_id):
    data = json.dumps(body).encode()
    req = urllib.request.Request('http://127.0.0.1:18321' + path, data=data,
                                 headers={'Content-Type': 'application/json', 'X-Request-Id': header_id})
    with urllib.request.urlopen(req, timeout=750) as response:
        return json.load(response)


def main():
    out = Path(os.environ['ARM_OUT'])
    item = json.loads(FIXTURE.read_text())
    count = len(item['token_ids'])
    assert 58000 <= count <= 60000
    payload = dict(model='dsv4-flash', prompt=item['token_ids'], temperature=0,
                   max_tokens=1, stream=False, logprobs=20, seed=0)
    payload_hash = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    rows = []
    for index in range(2):
        manifest = json.loads((HERE / ('capture-manifest-%d.json' % index)).read_text())
        active = HERE / 'active-manifest.json'
        temporary = active.with_suffix('.new')
        temporary.write_text(json.dumps(manifest))
        temporary.replace(active)
        before = time.time()
        response = request('/v1/completions', payload, 'firstdiv-%d' % index)
        row = dict(request=index, started=before, ended=time.time(),
                   payload_sha256=payload_hash, response=response)
        (out / ('request-%d.json' % index)).write_text(json.dumps(row, indent=2))
        assert response['usage']['prompt_tokens'] == count, response['usage']
        rows.append(row)
        print('PAIRED_REQUEST_COMPLETED', index, response['usage'], response['choices'], flush=True)
    (out / 'pair-summary.json').write_text(json.dumps(dict(
        requests=2, same_payload=True, prompt_tokens=count, payload_sha256=payload_hash,
        first_token_identical=(rows[0]['response']['choices'][0]['logprobs']['tokens'] ==
                               rows[1]['response']['choices'][0]['logprobs']['tokens']),
        reported_top_logprobs_identical=(rows[0]['response']['choices'][0]['logprobs'] ==
                                        rows[1]['response']['choices'][0]['logprobs']),
        natural_greedy=True, qualification=False), indent=2))


if __name__ == '__main__':
    main()
