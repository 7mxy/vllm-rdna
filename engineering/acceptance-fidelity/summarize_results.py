"""Summarize completed replay receipts without running a model."""
import json
from pathlib import Path


def main():
    replay = json.loads(Path('matched-live-replay.json').read_text())
    correction = json.loads(Path('correction-controls.json').read_text())
    projection = json.loads(Path('head-cpu-control.json').read_text())
    if len(replay['replays']) != 6 or len(correction) != 6 or len(projection) != 6:
        raise ValueError('incomplete six-capture evidence')
    out = dict(matched=[], correction=[], projection=[])
    for row in replay['replays']:
        out['matched'].append(dict(sample=Path(row['path']).name,
            native=row['native_proposals'], reference=row['reference']['proposals'],
            native_prefix=row['native_accepted_prefix'],reference_prefix=row['reference']['accepted_prefix'],
            reference_teacher_prefix=row['teacher']['accepted_prefix'],
            substitutions={k:dict(proposals=v['proposals'],prefix=v['accepted_prefix'])
                           for k,v in row['substitutions'].items()}))
    for row in correction:
        out['correction'].append(dict(sample=row['sample'],
            full_ids=row['full_ids'],incremental_ids=row['incremental_ids'],reverse_ids=row['reverse_sparse_ids'],
            full_prefix=row['full_prefix'],incremental_prefix=row['incremental_prefix'],reverse_prefix=row['reverse_prefix'],
            max_abs_incremental=max(r['incremental_vs_full']['max_abs'] for r in row['rows']),
            max_abs_reverse=max(r['reverse_sparse_vs_original']['max_abs'] for r in row['rows']),
            max_abs_incremental_logits=max(r['projection_max_abs_incremental'] for r in row['rows'])))
    for row in projection:
        out['projection'].append({k:v for k,v in row.items() if k != 'rows'})
    gen57 = next(row for row in projection if row['anchor'] == 41)
    out['projection_anchor41_slot1'] = gen57['rows'][0]
    gen57replay = next(row for row in replay['replays'] if row['path'].endswith('draft-57-full.pt'))
    out['boundaries_anchor41'] = gen57replay['reference']['boundaries']
    Path('evidence-summary.json').write_text(json.dumps(out,indent=2))
    print(json.dumps({k:v for k,v in out.items() if k != 'boundaries_anchor41'},indent=2))


if __name__ == '__main__':
    main()
