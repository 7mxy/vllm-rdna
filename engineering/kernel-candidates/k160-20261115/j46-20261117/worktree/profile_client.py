"""Bounded diagnostic workloads; these timings are NOT throughput qualification."""
import concurrent.futures
import json
import os
from pathlib import Path

from short_benchmark import OUT, post, request


def main():
    root = Path(os.environ['DSV4_KERNEL_PROFILE_DIR'])
    root.mkdir(exist_ok=True)
    trace = Path(os.environ['DSV4_ACCEPTANCE_TRACE_DIR'])
    trace.mkdir(exist_ok=True)
    with post('/tokenize', dict(model='dsv4-flash', prompt='The inventory entry is ordinary. ' * 4000)) as response:
        filler = json.load(response)['tokens']
    results = []
    try:
        for context, concurrency in ((6700, 1), (6700, 4), (16000, 1)):
            # Deliberately synthetic fixed-length cost probes, NOT retrieval tests.
            prompt = filler[:context]
            if len(prompt) != context:
                raise ValueError('Insufficient cost-probe fixture tokens')
            (root / 'enabled').write_text(json.dumps(dict(context=context, concurrency=concurrency)))
            (trace / 'enabled').write_text('profile acceptance diagnostic')
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                outputs = list(pool.map(lambda _: request(prompt, 64), range(concurrency)))
            results.append(dict(context=context, concurrency=concurrency, outputs=outputs))
            (root / 'enabled').unlink(missing_ok=True)
            (trace / 'enabled').unlink(missing_ok=True)
    finally:
        (root / 'enabled').unlink(missing_ok=True)
        (trace / 'enabled').unlink(missing_ok=True)
    (OUT / 'profile-outputs.json').write_text(json.dumps(results, indent=2))
    # Infrastructure completion, not a model-correctness or speedup verdict.
    print('DIAGNOSTIC_PROFILE_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
