"""Small physical-capture pilot; no end-to-end KV equivalence PASS implied."""
import concurrent.futures
import json
import os
from pathlib import Path

from short_benchmark import OUT, post, request


def tokenize(text):
    with post('/tokenize', dict(model='dsv4-flash', prompt=text)) as response:
        return json.load(response)['tokens']


def main():
    directory = Path(os.environ['DSV4_PHYSICAL_KV_DIR'])
    directory.mkdir(exist_ok=True)
    trace = Path(os.environ['DSV4_ACCEPTANCE_TRACE_DIR'])
    trace.mkdir(exist_ok=True)
    outputs = []
    probes = [tokenize('The inventory entry is ordinary. ' * 40)[:128],
              tokenize('List the first ten prime numbers, comma separated. Answer directly.'),
              tokenize('Compute 17 times 19 and explain the calculation briefly.')]
    try:
        for phase, prompts in [('Repeat', probes[:1]), ('Primes', probes[1:2]),
                               ('Arithmetic', probes[2:3]), ('Concurrent', probes + probes[:1])]:
            control = directory / 'enabled.next'
            control.write_text(json.dumps(dict(phase=phase, layers=[2, 8, 42],
                ranks=[0, 1, 2, 3], target_layers=43, max_per_layer=3)))
            control.replace(directory / 'enabled.json')
            (trace / 'enabled').write_text('physical-pilot diagnostic')
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as pool:
                results = list(pool.map(lambda p: request(p, 16), prompts))
            outputs.append(dict(phase=phase, prompt_ids=prompts, results=results))
            (directory / 'enabled.json').unlink(missing_ok=True)
            (trace / 'enabled').unlink(missing_ok=True)
    finally:
        (directory / 'enabled.json').unlink(missing_ok=True)
        (trace / 'enabled').unlink(missing_ok=True)
    packets = list(directory.glob('native-*.pt'))
    if not packets:
        raise RuntimeError('Physical GPU capture produced no actual cache packets')
    (OUT / 'physical-pilot-outputs.json').write_text(json.dumps(dict(
        outputs=outputs, packet_count=len(packets), scope='Three-layer pilot; same-history reference pending'), indent=2))
    print('PHYSICAL_CAPTURE_PILOT_COMPLETE', len(packets), flush=True)


if __name__ == '__main__':
    main()
