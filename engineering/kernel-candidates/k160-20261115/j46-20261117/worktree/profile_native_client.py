"""Targeted RDNA entry-point profile and real four-active-request shape probe."""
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
        # Shorter c4 prefill and longer outputs permit four requests to coexist
        # in decode. The hook records c4 only when all four are actually active.
        for context, concurrency, count in ((6700, 1, 64), (1024, 4, 256), (16000, 1, 64)):
            prompt = filler[:context]
            if len(prompt) != context:
                raise ValueError('Insufficient fixed fixture')
            (root / 'enabled').write_text(json.dumps(dict(context=context, concurrency=concurrency,
                                                        min_active_reqs=concurrency)))
            (trace / 'enabled').write_text('native-entry diagnostic, not throughput qualification')
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                outputs = list(pool.map(lambda _: request(prompt, count), range(concurrency)))
            results.append(dict(context=context, concurrency=concurrency, outputs=outputs))
            (root / 'enabled').unlink(missing_ok=True)
            (trace / 'enabled').unlink(missing_ok=True)
    finally:
        (root / 'enabled').unlink(missing_ok=True)
        (trace / 'enabled').unlink(missing_ok=True)
    (OUT / 'profile-outputs.json').write_text(json.dumps(results, indent=2))
    print('NATIVE_ENTRY_PROFILE_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
