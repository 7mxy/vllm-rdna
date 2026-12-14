"""EOS-respecting templated-chat measurement; no model/service configuration changes."""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from sustained_measure import HTTP, ROOT, refill


def chat_tokens(base, prompt):
    response = json.loads(HTTP.fetch(base, '/tokenize', dict(model='dsv4-flash',
        messages=[dict(role='user', content=prompt)], add_generation_prompt=True,
        chat_template_kwargs={'thinking': False}), timeout=30))
    ids = response['tokens']
    if not ids or not all(type(token) is int for token in ids):
        raise RuntimeError('Chat tokenizer did not return token IDs')
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out/'logs').mkdir()
    base = 'http://127.0.0.1:18320'
    tree = ast.parse((ROOT/'moe-bench/multi_decode.py').read_text())
    prompts = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                   and getattr(n.targets[0], 'id', '') == 'P')[:8]
    tokenized = [chat_tokens(base, prompt) for prompt in prompts]
    (out/'manifest.json').write_text(json.dumps(dict(phase='P0', run_id=out.name,
        hypothesis='Templated chat with EOS respected yields a meaningful serving workload, unlike forced raw completion after initial EOS.',
        prechange_checkpoint='P0-chat-seal-001', model='dsv4-flash',
        thinking=False, template_source='Live /tokenize chat endpoint with generation prompt.',
        generation_endpoint='/v1/completions using template-generated input IDs',
        max_tokens_per_request=512, repeats=2, concurrency_order=[[1, 2, 4], [4, 2, 1]],
        respect_eos=True, temperature=0, seed=20261129, return_token_ids=True,
        production_changed=False, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        limits='48 requests, at most24576 output tokens, outer client cap1800s; per-request240s.',
        prompt_token_ids=tokenized), indent=2)+'\n')
    (out/'rollback.md').write_text('''# P0 chat measurement rollback

No runtime/model change. Stop only the owned HTTP client to prevent new requests,
verify its admitted requests drain and production health remains200. Never stop
or restart the server as cleanup. The pre-change helper snapshot and fingerprints
are in P0-chat-seal-001. Restore only this helper if needed, after checking for
intervening edits/active clients; preserve results and do not touch V4 rollback files.

Request-local thinking=false, EOS policy and input template are measurement choices,
not production defaults or model tuning. Do not compare these rates directly with
old raw-prompt ignore_eos benchmarks or report them as a weight/kernel improvement.
''')
    report = dict(state='running', started_utc=datetime.now(timezone.utc).isoformat(),
        protocol='EOS-respecting, server-templated non-thinking chat, continuous refill, max512 tokens; token-ID SSE enabled uniformly.',
        production_changed=False, stages=[])
    def save():
        tmp = out/'result.tmp'
        tmp.write_text(json.dumps(report, indent=2)+'\n')
        tmp.replace(out/'result.json')
    save()
    try:
        for repeat, order in enumerate(((1, 2, 4), (4, 2, 1)), 1):
            for c in order:
                before = HTTP.ensure_idle(base)
                stage = dict(repeat=repeat, concurrency=c, state='running', requests=[],
                             started_utc=datetime.now(timezone.utc).isoformat())
                report['stages'].append(stage)
                save()
                def one(index, ids, barrier):
                    record = HTTP.stream_one(base, ids, 512, barrier,
                        diagnostic=True, token_events=True, respect_eos=True)
                    record['prompt_index'] = index
                    return record
                def progress(record):
                    stage['requests'].append(record)
                    save()
                def admit():
                    m = HTTP.metrics(base)
                    return HTTP.total(m, 'num_requests_running')+HTTP.total(m, 'num_requests_waiting') <= c
                records = refill(tokenized, c, one, admit, progress)
                after = HTTP.metrics(base)
                start = min(r['start_monotonic'] for r in records)
                finish = max(r['finish_monotonic'] for r in records)
                n = sum(r['completion_tokens'] for r in records)
                observed = HTTP.total(after, 'generation_tokens_total')-HTTP.total(before, 'generation_tokens_total')
                max_gap = max((b['offset_seconds']-a['offset_seconds']
                    for r in records for a, b in zip(
                        [e for e in r['all_choice_timeline'] if e['token_ids']],
                        [e for e in r['all_choice_timeline'] if e['token_ids']][1:])), default=0)
                stage.update(state='complete', requests=records, tokens=n, seconds=finish-start,
                    aggregate_tokens_per_second=n/(finish-start), max_token_event_gap_seconds=max_gap,
                    mean_ttft_seconds=sum(r['ttft_seconds'] or 0 for r in records)/len(records),
                    observed_generation_tokens=observed, other_generation_detected=observed != n,
                    finished_utc=datetime.now(timezone.utc).isoformat())
                save()
                print(f"chat rep{repeat} c{c}: {n} tokens, {n/(finish-start):.2f} tok/s; "
                      f"max token gap {max_gap:.3f}s; empty outputs {sum(r['output_characters']==0 for r in records)}", flush=True)
                if observed != n:
                    raise RuntimeError('Unexpected generation; stop admission')
        report['state'] = 'complete'
    except BaseException as error:
        report.update(state='failed', error=repr(error))
        if report['stages'] and report['stages'][-1]['state'] == 'running':
            report['stages'][-1]['state'] = 'failed'
        raise
    finally:
        report['finished_utc'] = datetime.now(timezone.utc).isoformat()
        save()
        (out/'handoff.json').write_text(json.dumps(dict(status=report['state'], active_run=None,
            objective_complete=False, production_changed=False,
            next_action='Summarize chat token-ID repeatability, throughput and true token stalls; use this as separate control from old raw ignored-EOS workload.'), indent=2)+'\n')


if __name__ == '__main__':
    main()
