"""Discriminate invisible token production from content silence over local HTTP."""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import threading

from sustained_measure import HTTP, ROOT, refill


def gap_summary(record):
    timeline = record['all_choice_timeline']
    token_events = [e for e in timeline if e['token_ids']]
    content_events = [e for e in timeline if e['chars']]
    token_gaps = [b['offset_seconds']-a['offset_seconds'] for a, b in zip(token_events, token_events[1:])]
    content_gaps = []
    for a, b in zip(content_events, content_events[1:]):
        duration = b['offset_seconds']-a['offset_seconds']
        if duration >= .5:
            inside = [event for event in token_events if a['offset_seconds'] < event['offset_seconds'] < b['offset_seconds']]
            content_gaps.append(dict(seconds=duration, token_events_inside=len(inside),
                tokens_inside=sum(len(e['token_ids']) for e in inside),
                empty_text_tokens_inside=sum(len(e['token_ids']) for e in inside if not e['chars']),
                token_ids_inside=[token for event in inside for token in event['token_ids']]))
    return dict(max_token_event_gap_seconds=max(token_gaps, default=0),
                max_content_event_gap_seconds=max((b['offset_seconds']-a['offset_seconds'] for a, b in zip(content_events, content_events[1:])), default=0),
                empty_text_tokens=sum(len(e['token_ids']) for e in token_events if not e['chars']),
                token_count=len(record['generated_token_ids']),
                longest_content_gaps=sorted(content_gaps, key=lambda g: g['seconds'], reverse=True)[:5])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out/'logs').mkdir()
    report = dict(state='running', started_utc=datetime.now(timezone.utc).isoformat(),
                  production_changed=False, cases=[], interpretation='Token-ID mode changes HTTP rendering path, not model math; diagnostic only, not a speed receipt.')
    def save():
        tmp = out/'result.tmp'
        tmp.write_text(json.dumps(report, indent=2)+'\n')
        tmp.replace(out/'result.json')
    (out/'manifest.json').write_text(json.dumps(dict(phase='P0',
        hypothesis='Repeated French Revolution content gaps may contain generated tokens with no visible text.',
        prechange_checkpoint='P0-token-event-seal-001',
        changed_lever='HTTP return_token_ids=true and all-choice SSE capture only.',
        max_requests=6, max_generated_tokens=2400, per_request_timeout_seconds=240,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), production_changed=False), indent=2)+'\n')
    (out/'rollback.md').write_text('''# P0 token-event diagnostic rollback

No production or model change. Stop only the owned HTTP client to prevent new
submissions, then verify server request drain and health. Do not restart the server.
The prior HTTP helper is snapshotted in P0-token-event-seal-001; restore that one
file only if needed after checking intervening edits and active client ownership.
Keep result/manifest/logs as evidence. No old V4 rollback files are involved.
''')
    tree = ast.parse((ROOT/'moe-bench/multi_decode.py').read_text())
    prompts = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                   and getattr(n.targets[0], 'id', '') == 'P')
    base = 'http://127.0.0.1:18320'
    save()
    try:
        for label, indices in [('c1-french-1', [2]), ('c1-tcp-control', [0]),
                               ('c1-french-2', [2]), ('c2-french-go', [2, 3]),
                               ('c1-french-3', [2])]:
            before = HTTP.ensure_idle(base)
            def run(index, prompt_index, barrier):
                item = HTTP.stream_one(base, prompts[prompt_index], 400, barrier,
                                       diagnostic=True, token_events=True)
                item.update(prompt_index=prompt_index, gap_summary=gap_summary(item))
                return item
            records = refill(indices, len(indices), run)
            after = HTTP.metrics(base)
            case = dict(label=label, requests=records,
                        observed_generated_tokens=HTTP.total(after, 'generation_tokens_total')-HTTP.total(before, 'generation_tokens_total'))
            report['cases'].append(case)
            save()
            if case['observed_generated_tokens'] != 400*len(indices):
                raise RuntimeError('Unexpected generation; stop admission')
            for record in records:
                summary = record['gap_summary']
                print(f"{label} prompt{record['prompt_index']}: content gap {summary['max_content_event_gap_seconds']:.3f}s; "
                      f"token gap {summary['max_token_event_gap_seconds']:.3f}s; empty-text tokens {summary['empty_text_tokens']}", flush=True)
        report['state'] = 'complete'
    except BaseException as error:
        report.update(state='failed', error=repr(error))
        raise
    finally:
        report['finished_utc'] = datetime.now(timezone.utc).isoformat()
        save()
        (out/'handoff.json').write_text(json.dumps(dict(status=report['state'],
            active_run=None, objective_complete=False, production_changed=False,
            next_action='Compare empty-text token events and true token-event stalls; advance to next discriminating runtime/candidate step without assuming content gaps are GPU stalls.'), indent=2)+'\n')


if __name__ == '__main__':
    main()
