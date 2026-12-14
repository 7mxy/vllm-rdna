"""Short accepted-token traces; deliberately excluded from performance claims."""
import concurrent.futures
import json
import os
from pathlib import Path

from short_benchmark import OUT, PROMPTS, post, request


def main():
    trace = Path(os.environ['DSV4_ACCEPTANCE_TRACE_DIR'])
    trace.mkdir(parents=True, exist_ok=True)
    trace.joinpath('enabled').write_text('short diagnostic only')
    prompts = []
    for prompt in PROMPTS:
        with post('/tokenize', dict(model='dsv4-flash', messages=[dict(role='user', content=prompt)], add_generation_prompt=True)) as response:
            prompts.append(json.load(response)['tokens'])
    records = []
    try:
        for i, ids in enumerate(prompts[:2]):
            records.append(dict(kind='single', prompt_index=i, prompt_ids=ids, result=request(ids, 32)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            outputs = list(pool.map(lambda ids: request(ids, 24), prompts))
        records.append(dict(kind='concurrent4', prompt_ids=prompts, results=outputs))
        for n in (1, 2, 7):
            records.append(dict(kind='output_boundary', budget=n, result=request(prompts[0], n)))
    finally:
        trace.joinpath('enabled').unlink(missing_ok=True)
    (OUT / 'diagnostic-outputs.json').write_text(json.dumps(records, indent=2))
    print('DIAGNOSTIC_OUTPUTS_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
