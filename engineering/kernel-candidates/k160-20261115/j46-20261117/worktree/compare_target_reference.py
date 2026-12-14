"""Join independent target-only and speculative captures by logical query identity."""
import collections
import hashlib
import json

import torch

from inspect_physkv_provenance import ROOT, HERE, NAMES
from physical_kv import logical_rows_from_mapping, effective_bytes, unpack


def queries(path):
    p = torch.load(path, map_location='cpu', weights_only=True)
    logical = {}
    for name, table, ratio in (('swa','swa_block_table',1),
                               ('compressed','compressed_block_table',p['compress_ratio'])):
        if name in p:
            logical[name] = logical_rows_from_mapping(p[name],p[table],p['token_to_request'],p['positions'],ratio)
    rows=[]
    for i,position in enumerate(p['positions'].tolist()):
        row=dict(packet=path.name, query=i, phase=p['phase'], num_queries=len(p['positions']),
            request_id=p['request_ids'][i], q=p['q'][i], output=p['native_output'][i], caches={},
            scale=p['scale'],sink=p.get('sink'))
        for name, selections in logical.items():
            part=p[name]
            start,end=part['csr_indptr'][i:i+2].tolist()
            indices=part['csr_to_packet'][start:end]
            row['caches'][name]=dict(logical=selections[i],bytes=effective_bytes(part)[indices],values=unpack(part)[indices])
        if 'histories' in p:
            req=int(p['token_to_request'][i])
            first=next(j for j in range(i+1) if int(p['token_to_request'][j])==req)
            history=p['histories'][req]['accepted_prefix'] + p['input_ids'][first:i].tolist()
            assert len(history)==position
            assert hashlib.sha256(json.dumps(history).encode()).hexdigest()==p['input_prefix_sha256'][i]
        key=(p['layer'],p['rank'],position,int(p['input_ids'][i]),p['input_prefix_sha256'][i])
        rows.append((key,row))
    return rows


def compare(a,b):
    sink_equal=(a.get('sink') is None and b.get('sink') is None) or (
        a.get('sink') is not None and b.get('sink') is not None and
        torch.equal(a['sink'].contiguous().view(torch.uint8),b['sink'].contiguous().view(torch.uint8)))
    result=dict(q_equal=torch.equal(a['q'].contiguous().view(torch.uint8),b['q'].contiguous().view(torch.uint8)),
        output_equal=torch.equal(a['output'].contiguous().view(torch.uint8),b['output'].contiguous().view(torch.uint8)),
        scale_equal=a.get('scale')==b.get('scale'),sink_equal=sink_equal,
        q_max_abs=float((a['q'].float()-b['q'].float()).abs().max()),
        output_max_abs=float((a['output'].float()-b['output'].float()).abs().max()),caches={})
    for name,x in a['caches'].items():
        y=b['caches'][name]
        part=dict(logical_selection_equal=x['logical']==y['logical'])
        if part['logical_selection_equal']:
            changed=(x['bytes']!=y['bytes']).any(dim=1)
            part.update(bytes_equal=torch.equal(x['bytes'],y['bytes']),
                values_equal=torch.equal(x['values'],y['values']),
                max_abs=float((x['values']-y['values']).abs().max()) if x['values'].numel() else 0,
                differing_logical_rows=[logical for logical,flag in zip(x['logical'],changed.tolist()) if flag])
        result['caches'][name]=part
    result['kv_equal']=all(p.get('bytes_equal',False) for p in result['caches'].values())
    return result


def main():
    torch.set_num_threads(4)
    reference=collections.defaultdict(list)
    for path in sorted((ROOT/'kernel-kerneltargetref2-T'/'physical').glob('native-*.pt')):
        for key,row in queries(path):
            reference[key].append(row)
    report=dict(scope='Target-only teacher-forced short KV diagnostic, not full qualification',
        reference_queries=sum(map(len,reference.values())),reference_keys=len(reference),repeat={},speculative={})
    repeat_counts=collections.Counter()
    repeat_diffs=[]
    for key,rows in reference.items():
        if len(rows)!=2:
            repeat_counts['not_exactly_two_repeats']+=1
            continue
        d=compare(*rows)
        repeat_counts['matched']+=1
        repeat_counts['kv_equal']+=d['kv_equal']
        repeat_counts['q_equal']+=d['q_equal']
        repeat_counts['output_equal']+=d['output_equal']
        if not d['kv_equal'] or not d['q_equal'] or not d['output_equal']:
            repeat_diffs.append(dict(key=list(key),packets=[r['packet'] for r in rows],comparison=d))
    report['repeat']=dict(counts=dict(repeat_counts),differences=repeat_diffs)
    for name in NAMES:
        counts=collections.Counter()
        layer_counts=collections.defaultdict(collections.Counter)
        diffs=[]
        for path in sorted((ROOT/name/'physical').glob('native-*.pt')):
            for key,row in queries(path):
                if key not in reference:
                    counts['unmatched_queries']+=1
                    continue
                d=compare(row,reference[key][0])
                for counter in (counts,layer_counts[key[0]]):
                    counter['matched']+=1
                    counter['kv_equal']+=d['kv_equal']
                    counter['q_equal']+=d['q_equal']
                    counter['output_equal']+=d['output_equal']
                if not d['kv_equal'] or not d['q_equal'] or not d['output_equal']:
                    diffs.append(dict(key=list(key),spec_packet=row['packet'],spec_query=row['query'],
                        reference_packet=reference[key][0]['packet'],comparison=d))
        report['speculative'][name]=dict(counts=dict(counts),by_layer={k:dict(v) for k,v in layer_counts.items()},differences=diffs)
    with (HERE/'local-evidence'/'target-reference-comparison-v1.json').open('x') as f:
        json.dump(report,f,indent=2)
    print('reference',report['reference_queries'],report['reference_keys'],'repeat',dict(repeat_counts))
    for name,row in report['speculative'].items():
        print(name,row['counts'],row['by_layer'])
        rank0=[d for d in row['differences'] if d['key'][1]==0]
        print('rank0 first divergences',[(d['key'][:4],{k:v.get('differing_logical_rows',[])[:3] for k,v in d['comparison']['caches'].items()}) for d in rank0[:8]])


if __name__=='__main__':
    main()
