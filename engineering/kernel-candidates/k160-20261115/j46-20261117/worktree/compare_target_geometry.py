"""Reuse the bounded partial c4 capture; do not treat its failed gate as PASS."""
import collections
import json
import sys

import torch

from compare_target_reference import queries, compare
from inspect_physkv_provenance import ROOT,HERE,NAMES


def matrix(revision, stage=False):
    """Compare a complete same-boot corrected c1/c4 matrix, including repeats."""
    grouped=collections.defaultdict(list)
    inventory=collections.Counter()
    for path in sorted((ROOT/('kernel-'+revision+'-T')/'physical').glob('native-*.pt')):
        for key,row in queries(path):
            grouped[key].append(row)
            inventory[(row['phase'],key[0],key[1])]+=1
    counts=collections.Counter()
    layers=collections.defaultdict(collections.Counter)
    duplicate_counts=collections.Counter()
    differences=[]
    unmatched=[]
    for key,rows in grouped.items():
        reference=next((row for row in rows if 'C1R0' in row['phase'] or row['phase']=='StageC1'),None)
        if reference is None:
            unmatched.append(list(key))
            continue
        for row in rows:
            if row is reference:
                continue
            d=compare(reference,row)
            for counter in (counts,layers[key[0]]):
                counter['matched']+=1
                for name in ('kv_equal','q_equal','output_equal'):
                    counter[name]+=d[name]
            if not all(d[name] for name in ('kv_equal','q_equal','output_equal')):
                differences.append(dict(key=list(key),reference_packet=reference['packet'],
                    packet=row['packet'],query=row['query'],comparison=d))
        packets=collections.defaultdict(list)
        for row in rows:
            packets[row['packet']].append(row)
        for duplicates in packets.values():
            for row in duplicates[1:]:
                d=compare(duplicates[0],row)
                duplicate_counts['matched']+=1
                for name in ('kv_equal','q_equal','output_equal'):
                    duplicate_counts[name]+=d[name]
    assert grouped and counts['matched'] and duplicate_counts['matched'], 'Missing real c1/c4 or sameforward coverage'
    filename='target-stage-outputs.json' if stage else 'target-reference-outputs.json'
    output_data=json.loads((ROOT/('kernel-'+revision+'-T')/filename).read_text())
    outputs=output_data['results' if stage else 'outputs']
    phases={'StageC'+str(row['concurrency']) for row in outputs} if stage else {row['phase'] for row in outputs}
    environment=json.loads((ROOT/('kernel-'+revision+'-T')/'experiment.json').read_text())['env']
    focus=environment.get('DSV4_REFERENCE_FOCUS_LAYER')
    expected_layers=(sorted({key[0] for key in grouped}) if stage else
                     [int(focus)] if focus is not None else (2,8,42))
    missing=[dict(phase=phase,layer=layer,rank=rank) for phase in sorted(phases)
             for layer in expected_layers for rank in range(4) if not inventory[(phase,layer,rank)]]
    expected_phases=2 if stage else 8
    complete=len(outputs)==expected_phases and len(phases)==expected_phases and not missing
    verdict='PASS' if complete and not differences and not unmatched else ('FAIL' if differences else 'INCOMPLETE')
    target=HERE/'local-evidence'/(revision+('-stage-native' if stage else '-same-session')+'-geometry-v1.json')
    scope=('Focused L'+str(focus)+' native boundaries; not full-depth qualification. ' if focus is not None else '')
    scope+='Same-session forced-history target-only consumedKV/Q/attention; not natural or graph qualification'
    with target.open('x') as stream:
        json.dump(dict(verdict=verdict,scope=scope,expected_layers=list(expected_layers),
            counts=dict(counts),by_layer={k:dict(v) for k,v in layers.items()},sameforward=dict(duplicate_counts),
            differences=differences,unmatched=unmatched,missing_coverage=missing,
            inventory=[dict(phase=k[0],layer=k[1],rank=k[2],queries=v) for k,v in sorted(inventory.items())]),stream,indent=2)
    print(json.dumps(dict(verdict=verdict,counts=dict(counts),by_layer={k:dict(v) for k,v in layers.items()},
        sameforward=dict(duplicate_counts),differences=len(differences),unmatched=len(unmatched),
        missing_coverage=len(missing),evidence=str(target)),indent=2))


def main():
    torch.set_num_threads(4)
    if '--matrix' in sys.argv:
        return matrix(sys.argv[sys.argv.index('--matrix')+1])
    if '--stage' in sys.argv:
        return matrix(sys.argv[sys.argv.index('--stage')+1], stage=True)
    c1={}
    for path in sorted((ROOT/'kernel-kerneltargetref2-T'/'physical').glob('native-*.pt')):
        for key,row in queries(path):
            c1.setdefault(key,row)
    c4=collections.defaultdict(list)
    inventory=collections.Counter()
    for path in sorted((ROOT/'kernel-kerneltargetref3-T'/'physical').glob('native-*.pt')):
        for key,row in queries(path):
            c4[key].append(row)
            inventory[(row['phase'],row['num_queries'])]+=1
    if '--duplicates-only' in sys.argv:
        counts=collections.defaultdict(collections.Counter)
        evidence=[]
        for key,rows in c4.items():
            groups=collections.defaultdict(list)
            for row in rows:
                groups[row['packet']].append(row)
            for packet,same_step in groups.items():
                for other in same_step[1:]:
                    d=compare(same_step[0],other)
                    counter=counts[key[0]]
                    counter['same_step_duplicate_queries']+=1
                    counter['kv_equal']+=d['kv_equal']
                    counter['q_equal']+=d['q_equal']
                    counter['output_equal']+=d['output_equal']
                    if key[1]==0:
                        evidence.append(dict(key=list(key),packet=packet,
                            requests=[same_step[0]['request_id'],other['request_id']],comparison=d))
        target=HERE/'local-evidence'/'target-c4-identical-history-same-step-v1.json'
        with target.open('x') as f:
            json.dump(dict(scope='Partial failed capture; valid existing operands only',
                by_layer={k:dict(v) for k,v in counts.items()},rank0_evidence=evidence),f,indent=2)
        print('same-forward identical logical query comparisons', {k:dict(v) for k,v in counts.items()})
        print('first rank0',[(e['key'][:4],e['comparison']['q_max_abs'],
            {k:p.get('differing_logical_rows',[])[:3] for k,p in e['comparison']['caches'].items()}) for e in evidence[:4]])
        return
    report=dict(scope='Partial failed c4 arm retained as diagnostic evidence only; byte cap terminated arm',
        inventory=[dict(phase=k[0],native_queries=k[1],captured_queries=v) for k,v in inventory.items()],
        c1_vs_c4={},within_c4={},old_speculative={})
    counts=collections.Counter()
    diffs=[]
    repeat_counts=collections.Counter()
    for key,rows in c4.items():
        for row in rows:
            if key in c1:
                d=compare(c1[key],row)
                counts['matched']+=1
                counts['kv_equal']+=d['kv_equal']
                counts['q_equal']+=d['q_equal']
                counts['output_equal']+=d['output_equal']
                if key[1]==0:
                    diffs.append(dict(key=list(key),packet=row['packet'],native_queries=row['num_queries'],comparison=d))
        for row in rows[1:]:
            d=compare(rows[0],row)
            repeat_counts['matched']+=1
            repeat_counts['kv_equal']+=d['kv_equal']
            repeat_counts['q_equal']+=d['q_equal']
            repeat_counts['output_equal']+=d['output_equal']
    report['c1_vs_c4']=dict(counts=dict(counts),rank0_comparisons=diffs)
    report['within_c4']=dict(counts=dict(repeat_counts))
    for name in NAMES:
        counts=collections.Counter()
        by_layer=collections.defaultdict(collections.Counter)
        comparisons=[]
        for path in sorted((ROOT/name/'physical').glob('native-*.pt')):
            for key,row in queries(path):
                if key not in c4:
                    continue
                # All candidates retained, not a cherry-picked best match.
                outcomes=[compare(row,candidate) for candidate in c4[key]]
                for counter in (counts,by_layer[key[0]]):
                    counter['matched_query_identities']+=1
                    counter['all_candidates_kv_equal']+=all(d['kv_equal'] for d in outcomes)
                    counter['any_candidate_kv_equal']+=any(d['kv_equal'] for d in outcomes)
                    counter['any_candidate_q_equal']+=any(d['q_equal'] for d in outcomes)
                    counter['any_candidate_output_equal']+=any(d['output_equal'] for d in outcomes)
                if key[1]==0:
                    comparisons.append(dict(key=list(key),packet=row['packet'],outcomes=outcomes))
        report['old_speculative'][name]=dict(counts=dict(counts),by_layer={k:dict(v) for k,v in by_layer.items()},rank0_comparisons=comparisons)
    with (HERE/'local-evidence'/'target-geometry-comparison-v1.json').open('x') as f:
        json.dump(report,f,indent=2)
    print('capture inventory',report['inventory'])
    print('c1_vs_c4',dict(counts=report['c1_vs_c4']['counts']))
    print('within_c4',report['within_c4'])
    for name,data in report['old_speculative'].items():
        print(name,data['counts'],data['by_layer'])
    print('rank0 c1vs4 first',[(d['key'][:4],d['native_queries'],d['comparison']['q_max_abs'],d['comparison']['output_max_abs']) for d in diffs[:6]])


if __name__=='__main__':
    main()
