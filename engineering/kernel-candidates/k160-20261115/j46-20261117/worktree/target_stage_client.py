"""One c1 and one c4 forced-history first-stage diagnostic, not a benchmark."""
import concurrent.futures
import json
import os
from pathlib import Path

from short_benchmark import OUT,request


def stage_control(concurrency, residual=False):
    control=dict(phase='StageC'+str(concurrency),layers=[],ranks=[0],
        stage_layers=[0,1,2],stage_positions=[0,1,12,13])
    if residual:
        control.update(layers=[8],ranks=[0,1,2,3],capture_positions=[12,13],max_per_layer=4,
            stage_layers=list(range(9)),stage_positions=list(range(14)),
            stage_byte_cap=64*1024**2,
            stage_names_by_layer={str(layer):['layer_output'] for layer in range(8)})
    return control


def main():
    fixtures=json.loads(Path(os.environ['DSV4_FORCE_HISTORY_FILE']).read_text())
    fixture=next(f for f in fixtures['by_prompt_sha256'].values() if f['label']=='Primes')
    directory=Path(os.environ['DSV4_PHYSICAL_KV_DIR'])
    directory.mkdir(exist_ok=True)
    rows=[]
    try:
        for concurrency in (1,4):
            control=stage_control(concurrency,os.environ.get('DSV4_STAGE_RESIDUAL')=='1')
            temp=directory/'enabled.next'
            temp.write_text(json.dumps(control))
            temp.replace(directory/'enabled.json')
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                outputs=list(pool.map(lambda _:request(fixture['prompt_ids'],4),range(concurrency)))
            assert all(o['token_ids']==fixture['token_ids'][:4] for o in outputs)
            rows.append(dict(concurrency=concurrency,outputs=outputs))
            (directory/'enabled.json').unlink(missing_ok=True)
    finally:
        (directory/'enabled.json').unlink(missing_ok=True)
    files=list(Path(os.environ['DSV4_STAGE_DIR']).glob('stage-*.pt'))
    if len(files)<12:
        raise RuntimeError('First-stage hook did not execute; no inference from missing probes')
    if os.environ.get('DSV4_MOE_SUBSTAGE_DIR'):
        sub=list(Path(os.environ['DSV4_MOE_SUBSTAGE_DIR']).glob('stage-*.pt'))
        required={'router_output','route_weights','route_ids','shared_output','routed_output','gate_up_accum','down_accum'}
        observed={torch_packet_stage(p) for p in sub}
        if not required<=observed:
            raise RuntimeError('Required MoE substages not observed: '+str(required-observed))
        if os.environ.get('DSV4_CANONICAL_MOE_TP_REDUCE')=='1':
            repro=list(Path(os.environ['DSV4_MOE_SUBSTAGE_DIR']).glob('collective-reproducer-r*.json'))
            if len(repro)!=4 or not all(r['unique']==[1.] and r['equal_rows'] for p in repro for r in json.loads(p.read_text())):
                raise RuntimeError('Canonical BF16 collective reproducer failed exact fixed-order reference')
        if os.environ.get('DSV4_ATTN_COLLECTIVE_PROBE'):
            repro=list(Path(os.environ['DSV4_MOE_SUBSTAGE_DIR']).glob('attention-reproducer-r*.json'))
            if len(repro)!=4 or not all(json.loads(p.read_text())['fixed_unique']==[1.] and
                    json.loads(p.read_text())['fixed_equal_rows'] for p in repro):
                raise RuntimeError('Canonical FP32 attention collective reproducer failed')
    elif os.environ.get('DSV4_MOE_PROBE_DIR'):
        native=list(Path(os.environ['DSV4_MOE_PROBE_DIR']).glob('native-gemm-*.json'))
        if len(native)<2 or not all(json.loads(p.read_text())['model_output_unchanged'] for p in native):
            raise RuntimeError('Missing or mutating frozen native probes')
    with (OUT/'target-stage-outputs.json').open('x') as stream:
        json.dump(dict(results=rows,stage_packets=len(files),scope='Forced eager diagnostic only'),stream,indent=2)
    print('TARGET_FIRST_STAGE_DIAGNOSTIC_COMPLETE',len(files),flush=True)


def torch_packet_stage(path):
    # Filename format is fixed by the local capture writer.
    return path.name.split('stage-L',1)[1].split('-',1)[1].rsplit('-b',1)[0]


if __name__=='__main__':
    main()
