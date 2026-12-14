"""Locate first captured generating stage for equal logical token histories."""
import collections
import hashlib
import json
import sys

import torch

from inspect_physkv_provenance import ROOT,HERE

ORDER=['layer_input_hidden','layer_input_residual','layer_input_post_mix','layer_input_res_mix',
       'attn_pre','attn_post_mix','attn_comb_mix','attn_in',
       'q_pre_norm','q_ready','qr_norm','qr_kv','kv_norm','kv_ready','q_ready_mqa',
       'topk_indices','mqa_before_inverse_rope','mqa_after_inverse_rope','mqa_out',
       'wo_a_out','wo_b_partial','wo_b_out',
       'attn_collective_input','attn_collective_legacy','attn_collective_fixed',
       'attn_out','post_attn',
       'ffn_pre','ffn_post_mix','ffn_comb_mix','ffn_in','router_input','router_output',
       'route_ids','route_weights','routed_input','gate_up_quantized','gate_up_scales',
       'gate_up_accum','down_quantized','down_scales','down_accum','routed_output',
       'shared_input','shared_output','collective0_input','collective0_output',
       'collective1_input','collective1_output','ffn_out','layer_output']


def difference(a,b):
    reference=a.float()
    candidate=b.float()
    delta=(reference-candidate).abs()
    nonzero=reference!=0
    scale=float(reference.abs().max())
    maximum=float(delta.max())
    return dict(equal=torch.equal(a.view(torch.uint8),b.view(torch.uint8)),
        differing=int((reference!=candidate).sum()), max_abs=maximum,
        max_relative_nonzero_reference=float((delta[nonzero]/reference[nonzero].abs()).max()) if nonzero.any() else None,
        zero_reference_nonzero_candidate=int(((~nonzero)&(candidate!=0)).sum()),
        relative_to_reference_max=maximum/scale if scale else None)


def main():
    torch.set_num_threads(4)
    experiment=sys.argv[1] if len(sys.argv)>1 else 'kerneltargetstage1'
    rank=int(sys.argv[2]) if len(sys.argv)>2 else 0
    if '--summary' in sys.argv:
        path=HERE/'local-evidence'/(experiment+'-r'+str(rank)+'-stage-analysis-v1.json')
        saved=json.loads(path.read_text())
        print([r for r in saved['by_stage'] if r['stage'] in
            {'layer_input_hidden','attn_in','attn_out','post_attn','ffn_in','ffn_out','layer_output'}])
        return
    ref={}
    concurrent=[]
    paths=[]
    for directory in ('stages','moe-substages'):
        paths.extend((ROOT/('kernel-'+experiment+'-T')/directory).glob('stage-*.pt'))
    for path in sorted(paths):
        p=torch.load(path,map_location='cpu',weights_only=True)
        if p.get('rank',0)!=rank:
            continue
        for selected,source in enumerate(p['selected_rows']):
            req=next(i for i,(start,end) in enumerate(zip(p['query_boundaries'],p['query_boundaries'][1:])) if start<=source<end)
            start=p['query_boundaries'][req]
            history=p['histories'][req]['accepted_prefix']+p['input_ids'][start:source].tolist()
            digest=hashlib.sha256(json.dumps(history).encode()).hexdigest()
            assert digest==p['input_prefix_sha256'][source]
            assert len(history)==int(p['positions'][source])
            key=(p['layer'],p['stage'],int(p['positions'][source]),int(p['input_ids'][source]),digest)
            row=dict(packet=path.name,source_shape=p['source_shape'],batch_sequence=p['batch_sequence'],
                request_id=p['histories'][req]['request_id'],phase=p['phase'],values=p['values'][selected])
            if p['phase']=='StageC1' or 'C1R0' in p['phase']:
                if key in ref:
                    assert torch.equal(ref[key]['values'],row['values'])
                ref[key]=row
            else:
                concurrent.append((key,row))
    counts=collections.defaultdict(collections.Counter)
    per_query=collections.defaultdict(list)
    all_rows=[]
    simultaneous=collections.defaultdict(list)
    for key,row in concurrent:
        simultaneous[(row['batch_sequence'],key)].append(row)
        if key not in ref:
            continue
        d=difference(ref[key]['values'],row['values'])
        c=counts[(key[0],key[1])]
        c['matched']+=1
        c['equal']+=d['equal']
        entry=dict(layer=key[0],stage=key[1],position=key[2],input_id=key[3],
            phase=row['phase'],
            request_id=row['request_id'],prefix_sha=key[4],comparison=d,
            reference_packet=ref[key]['packet'],concurrent_packet=row['packet'],
            reference_shape=ref[key]['source_shape'],concurrent_shape=row['source_shape'])
        all_rows.append(entry)
        per_query[(row['phase'],row['request_id'],key[2],key[3],key[4])].append(entry)
    earliest=[]
    for key,rows in per_query.items():
        rows.sort(key=lambda r:(r['layer'],ORDER.index(r['stage'])))
        diff=next((r for r in rows if not r['comparison']['equal']),None)
        earliest.append(dict(phase=key[0],request_id=key[1],position=key[2],input_id=key[3],first_divergence=diff,
            preceding_equal_stages=[dict(layer=r['layer'],stage=r['stage']) for r in rows
                if diff is not None and (r['layer'],ORDER.index(r['stage']))<(diff['layer'],ORDER.index(diff['stage']))]))
    simultaneous_counts=collections.defaultdict(collections.Counter)
    for (_,key),rows in simultaneous.items():
        for other in rows[1:]:
            d=difference(rows[0]['values'],other['values'])
            c=simultaneous_counts[(key[0],key[1])]
            c['matched']+=1
            c['equal']+=d['equal']
    report=dict(scope='Eager target-only stage diagnostic, no speculative model or graph replay',
        by_stage=[dict(layer=k[0],stage=k[1],**v) for k,v in sorted(counts.items(),key=lambda x:(x[0][0],ORDER.index(x[0][1])))],
        simultaneous_by_stage=[dict(layer=k[0],stage=k[1],**v) for k,v in sorted(simultaneous_counts.items(),key=lambda x:(x[0][0],ORDER.index(x[0][1])))],
        earliest=earliest,comparisons=all_rows)
    output='target-first-stage-analysis-v1.json' if experiment=='kerneltargetstage1' else experiment+'-r'+str(rank)+'-stage-analysis-v1.json'
    with (HERE/'local-evidence'/output).open('x') as f:
        json.dump(report,f,indent=2)
    print('c1/c4 earliest',[(r['position'],None if r['first_divergence'] is None else
        (r['first_divergence']['layer'],r['first_divergence']['stage'],r['first_divergence']['comparison'])) for r in earliest])
    print('L0 stage counts',[r for r in report['by_stage'] if r['layer']==0])
    print('samebatch L0 stage counts',[r for r in report['simultaneous_by_stage'] if r['layer']==0])


if __name__=='__main__':
    main()
