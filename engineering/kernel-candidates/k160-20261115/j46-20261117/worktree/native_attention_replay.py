"""Frozen short L8 native attention replay, only inside the guarded GPU runner."""
import hashlib
import json
import os
from pathlib import Path

import torch

from physical_kv import read_consumed_cache, unpack


def compact_cache(packet):
    """Rebase consumed slots; preserve each packed payload and scale byte."""
    if packet is None:
        return (torch.zeros((1,1,584),dtype=torch.uint8),
                torch.empty(0,dtype=torch.int32),torch.zeros(2,dtype=torch.int32))
    block_size=packet['cache_shape'][1]
    count=len(packet['slots'])
    pages=max(1,(count+block_size-1)//block_size)
    cache=torch.zeros((pages,block_size,584),dtype=torch.uint8)
    flat=cache.view(pages,-1)
    for slot in range(count):
        page,offset=divmod(slot,block_size)
        flat[page,offset*576:(offset+1)*576]=packet['data'][slot]
        flat[page,block_size*576+offset*8:block_size*576+(offset+1)*8]=packet['scales'][slot]
    return cache,packet['csr_to_packet'].to(torch.int32),packet['csr_indptr'].to(torch.int32)


def select_rows(packet,query):
    a,b=packet['csr_indptr'][query:query+2].tolist()
    return packet['csr_to_packet'][a:b]


def fp64_reference(packet,query):
    chunks=[unpack(packet[name])[select_rows(packet[name],query)].double()
            for name in ('swa','compressed') if packet[name] is not None]
    kv=torch.cat(chunks)
    q=packet['q'][query].double()
    scores=(q@kv.T)*packet['scale']
    sink=packet.get('sink')
    if sink is not None:
        scores=torch.cat((scores,sink[:q.shape[0]].double().reshape(-1,1)),dim=1)
    probabilities=torch.softmax(scores,dim=1)[:,:len(kv)]
    return probabilities@kv


def tensor_sha(value):
    return hashlib.sha256(value.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def audit_operands(root):
    first=torch.load(root/'native-r3-L8-StageC1-0.pt',map_location='cpu',weights_only=True)
    concurrent=torch.load(root/'native-r3-L8-StageC4-2.pt',map_location='cpu',weights_only=True)
    left=next(i for i,p in enumerate(first['positions'].tolist()) if p==13)
    right=next(i for i,p in enumerate(concurrent['positions'].tolist()) if p==13)
    from compare_target_reference import queries,compare
    a={key:row for key,row in queries(root/'native-r3-L8-StageC1-0.pt')}
    b=dict(queries(root/'native-r3-L8-StageC4-2.pt'))
    key=next(key for key in a if key[2]==13)
    original=compare(a[key],b[key])
    assert original['q_equal'] and original['kv_equal'] and original['sink_equal'] and original['scale_equal'], original
    assert not original['output_equal'], 'Expected retained generating mismatch absent'
    return first,concurrent,left,right,key,original


def main():
    if os.environ.get('CAMPAIGN_OWNED_RUNNER')!='1':
        raise RuntimeError('Native replay requires established exclusive GPU runner')
    import vllm._custom_ops  # register exact preserved native implementation
    import vllm._rocm_C as native_module
    torch.set_num_threads(4)
    first,concurrent,left,right,key,original=audit_operands(Path(os.environ['DSV4_NATIVE_REPLAY_SOURCE']))
    operands=[]
    for name in ('swa','compressed'):
        source=first[name]
        cache,indices,pointers=compact_cache(source)
        selected=select_rows(source,left) if source is not None else torch.empty(0,dtype=torch.int64)
        # A single query, with the consumed row order unchanged.
        index=selected.to(torch.int32)
        pointer=torch.tensor([0,len(index)],dtype=torch.int32)
        checked=read_consumed_cache(cache,index,pointer,1)
        if source is not None:
            assert torch.equal(checked['data'][checked['csr_to_packet']],source['data'][selected])
            assert torch.equal(checked['scales'][checked['csr_to_packet']],source['scales'][selected])
        operands.append((cache.cuda(),index.cuda(),pointer.cuda()))
    q0=first['q'][left:left+1].cuda()
    sink=first.get('sink')
    sink=torch.empty(0,device='cuda',dtype=torch.float32) if sink is None else sink.float().cuda()
    guarded=[q0,sink]+[value for operand in operands for value in operand]
    before=[tensor_sha(value.cpu()) for value in guarded]
    trusted=fp64_reference(first,left)
    saved=first['native_output'][left]
    cases=[]
    fixed_cases=[]
    reference=None
    with torch.inference_mode():
        for batch in (1,2,4,13):
            q=q0.repeat(batch,1,1)
            packed=[]
            for cache,index,pointer in operands:
                packed.append((cache,index.repeat(batch),torch.arange(batch+1,device='cuda',dtype=torch.int32)*len(index)))
            output=torch.empty_like(q)
            batch_guard=[q]+[value for operand in packed for value in operand[1:]]
            batch_before=[tensor_sha(value.cpu()) for value in batch_guard]
            baseline=None
            repeat_equal=True
            for repeat in range(8):
                main,extra=packed
                torch.ops._rocm_C.sparse_mla_decode_rdna2(q,*main,*extra,
                    main[0].shape[1],main[0].shape[0]*main[0].shape[1],
                    extra[0].shape[1],extra[0].shape[0]*extra[0].shape[1],
                    float(first['scale']),sink,output)
                actual=output.cpu()
                if baseline is None:
                    baseline=actual.clone()
                repeat_equal &= torch.equal(actual,baseline)
            if reference is None:
                reference=baseline[0].clone()
            assert batch_before==[tensor_sha(value.cpu()) for value in batch_guard], 'Replay mutated batch operands'
            cases.append(dict(batch=batch,heads=q.shape[1],splits=max(1,min(32,288//(batch*(q.shape[1]//4)))),
                repeated_equal=repeat_equal,all_duplicate_rows_equal=all(torch.equal(row,baseline[0]) for row in baseline),
                equal_single_query=torch.equal(reference,baseline[0]),
                max_abs_vs_single_query=float((reference.float()-baseline[0].float()).abs().max()),
                max_abs_vs_fp64=float((baseline[0].double()-trusted).abs().max()),
                saved_c1_equal=torch.equal(saved,baseline[0]),sha256=tensor_sha(baseline[0])))
            if os.environ.get('DSV4_NATIVE_PARTITION_FALSIFIER')=='1':
                from canonical_native_attention import single_query_call
                from vllm.v1.attention.ops.rocm_rdna2_mla_sparse import _hip_sparse_attn_decode
                main,extra=packed
                arguments=dict(q=q,kv_cache=extra[0],swa_k_cache=main[0],swa_only=False,
                    topk_ragged_indices=extra[1],topk_ragged_indptr=extra[2],
                    swa_ragged_indices=main[1],swa_ragged_indptr=main[2],
                    attn_sink=sink if sink.numel() else None,scale=float(first['scale']),output=output)
                fixed_baseline=None
                fixed_repeat_equal=True
                for repeat in range(8):
                    single_query_call(_hip_sparse_attn_decode,arguments)
                    actual=output.cpu()
                    if fixed_baseline is None:
                        fixed_baseline=actual.clone()
                    fixed_repeat_equal &= torch.equal(actual,fixed_baseline)
                assert batch_before==[tensor_sha(value.cpu()) for value in batch_guard]
                fixed_cases.append(dict(batch=batch,repeated_equal=fixed_repeat_equal,
                    all_duplicate_rows_equal=all(torch.equal(row,fixed_baseline[0]) for row in fixed_baseline),
                    equal_single_query=all(torch.equal(reference,row) for row in fixed_baseline),
                    max_abs_vs_single_query=float((reference.float()-fixed_baseline.float()).abs().max()),
                    max_abs_vs_fp64=float((fixed_baseline[0].double()-trusted).abs().max()),
                    sha256=tensor_sha(fixed_baseline[0])))
    assert before==[tensor_sha(value.cpu()) for value in guarded], 'Replay mutated frozen operands'
    report=dict(original=original,logical_identity=list(key),cases=cases,fixed_cases=fixed_cases,
        native_module=str(native_module.__file__),
        native_module_sha256=hashlib.sha256(Path(native_module.__file__).read_bytes()).hexdigest(),
        saved_c1_max_abs_vs_fp64=float((saved.double()-trusted).abs().max()),
        saved_c4_max_abs_vs_fp64=float((concurrent['native_output'][right].double()-trusted).abs().max()),
        scope='Rebased frozen real operands, repeated identical queries on one GPU. No model/collectives/graph; SplitKV attribution requires fixed-partition falsifier.',
        preserved_query_sha256=tensor_sha(first['q'][left]))
    out=Path(os.environ['ARM_OUT'])
    (out/'native-attention-replay.json').write_text(json.dumps(report,indent=2))
    verdict=dict(replay_completed=True,frozen_operands_preserved=True,
        shape_difference_reproduced=any(not c['equal_single_query'] for c in cases))
    if fixed_cases:
        verdict['partition_regression_pass']=(verdict['shape_difference_reproduced'] and
            all(c['equal_single_query'] and c['repeated_equal'] and c['all_duplicate_rows_equal'] for c in fixed_cases))
    (out/'verdict.json').write_text(json.dumps(verdict))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
