"""Matched c1/cN (KP_CONC, default 4) copy of real_c3_probe.py. ordinary-text API probe; no GPU context or server mutation.

Usage: real_c3_probe.py BASE OUT_JSON [c1|c3|both]. Generated-output equality
is reported separately and never substituted for numerical equality gates.
"""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import sys
import threading
import time
import urllib.request

PROMPTS = [
    'Write a Python function that parses an nginx access log line into a dict, with error handling, and explain each step.',
    'Explain how a B-tree differs from an LSM tree for write-heavy workloads, with concrete trade-offs.',
    'Review this idea critically: caching JWT validation results in Redis keyed by token hash. List risks and mitigations.',
    'Describe how to bisect a performance regression across 200 commits in a C++ project, with concrete commands.',
]
N = int(__import__('os').environ.get('KP_CONC', '4'))


def request(base, prompt, barrier=None):
    body = dict(model='dsv4-flash', messages=[dict(role='user', content=prompt)],
                max_tokens=400, temperature=0, stream=True, stream_options=dict(include_usage=True))
    req = urllib.request.Request(base + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    if barrier:
        barrier.wait(timeout=30)
    start = time.perf_counter()
    first_choice = first_token = None
    content, reasoning, token_ids = [], [], []
    usage = None
    finish = None
    with urllib.request.urlopen(req, timeout=600) as response:
        for raw in response:
            line = raw.decode('utf-8', 'strict').strip()
            if not line.startswith('data:') or line.endswith('[DONE]'):
                continue
            obj = json.loads(line[5:])
            usage = obj.get('usage') or usage
            for choice in obj.get('choices', []):
                if first_choice is None:
                    first_choice = time.perf_counter()
                delta = choice.get('delta') or {}
                text = delta.get('content') or ''
                thought = delta.get('reasoning_content') or delta.get('reasoning') or ''
                if (text or thought) and first_token is None:
                    first_token = time.perf_counter()
                content.append(text)
                reasoning.append(thought)
                token_ids.extend(choice.get('token_ids') or delta.get('token_ids') or [])
                finish = choice.get('finish_reason') or finish
    end = time.perf_counter()
    if not usage or first_token is None or not usage.get('completion_tokens'):
        raise RuntimeError('Missing usage or generated-token event')
    content, reasoning = ''.join(content), ''.join(reasoning)
    canonical = json.dumps([content, reasoning], ensure_ascii=False, separators=(',', ':')).encode()
    return dict(prompt=prompt, completion_tokens=usage['completion_tokens'], prompt_tokens=usage['prompt_tokens'],
                wall_s=end - start, ttft_s=first_token - start, decode_s=end - first_token,
                decode_tok_s=usage['completion_tokens'] / (end - first_token),
                legacy_first_choice_tok_s=usage['completion_tokens'] / (end - first_choice),
                finish=finish, content=content, reasoning=reasoning,
                response_sha256=hashlib.sha256(canonical).hexdigest(), token_ids=token_ids or None)


def run(base, mode):
    started = time.perf_counter()
    if mode == 'c1':
        rows = [request(base, prompt) for prompt in PROMPTS[:N]]
    else:
        barrier = threading.Barrier(N)
        with concurrent.futures.ThreadPoolExecutor(max_workers=N) as pool:
            futures = [pool.submit(request, base, prompt, barrier) for prompt in PROMPTS[:N]]
            rows = [future.result() for future in futures]
    wall = time.perf_counter() - started
    return dict(mode=mode, wall_s=wall, aggregate_wall_tok_s=sum(row['completion_tokens'] for row in rows) / wall,
                mean_request_decode_tok_s=sum(row['decode_tok_s'] for row in rows) / len(rows), requests=rows)


if __name__ == '__main__':
    base, out = sys.argv[1], Path(sys.argv[2])
    mode = sys.argv[3] if len(sys.argv) > 3 else 'both'
    if mode not in ('c1', 'c3', 'c4', 'both'):
        raise ValueError('mode must be c1, c3 or both')
    if out.exists():
        raise FileExistsError('Preserve existing probe results')
    result = dict(base=base, max_tokens=400, temperature=0,
                  protocol='ordinary chat, default thinking policy, includes reasoning tokens',
                  runs=[run(base, name) for name in (('c1', 'c3') if mode == 'both' else (mode,))])
    with out.open('x') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps([{k: v for k, v in run.items() if k != 'requests'} for run in result['runs']]), flush=True)
