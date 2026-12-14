"""Diagnostic-only target replay; never counted as natural qualification."""
import json
import os
from pathlib import Path
import concurrent.futures

from short_benchmark import OUT, request


def capture_control(phase,concurrency,matrix,focus=None,deferred=False):
    if focus is not None and (not matrix or not 0<=focus<43):
        raise ValueError('Focus requires corrected matrix and layer0..42')
    control=dict(phase=phase,layers=[2,8,42],ranks=[0,1,2,3],
                 target_layers=43,max_per_layer=12 if matrix else 24)
    if matrix:
        control['capture_positions']=[12,13,16]
        if focus is not None:
            control.update(layers=[focus],capture_positions=[12,13,14,15,16],max_per_layer=20)
            if os.environ.get('DSV4_MOE_SUBSTAGE_DIR'):
                control['moe_probe_layer']=focus
        if phase.startswith('Primes'):
            control.update(stage_layers=list(range(43 if focus is None else focus+1)),
                stage_positions=[13,14,15,16],stage_names=['layer_output'],stage_byte_cap=64*1024**2)
            if focus is not None:
                control['stage_names_by_layer']={str(focus):None}
    elif concurrency==4:
        control['capture_positions']=[12,13,16,25,27,29]
    if deferred:
        if not matrix:
            raise ValueError('Deferred stages require corrected matrix')
        control['layers']=[]
        if 'stage_layers' in control:
            control.update(stage_deferred=True,stage_layers=list(range(43)),stage_positions=[13,14,16])
    return control


def main():
    fixtures = json.loads(Path(os.environ['DSV4_FORCE_HISTORY_FILE']).read_text())
    directory = Path(os.environ['DSV4_PHYSICAL_KV_DIR'])
    directory.mkdir(exist_ok=True)
    output = []
    matrix = os.environ.get('DSV4_REFERENCE_MATRIX') == '1'
    focus=int(os.environ['DSV4_REFERENCE_FOCUS_LAYER']) if 'DSV4_REFERENCE_FOCUS_LAYER' in os.environ else None
    deferred=os.environ.get('DSV4_REFERENCE_DEFER_STAGE')=='1'
    try:
        for repeat in range(2):
            for fixture in fixtures['by_prompt_sha256'].values():
                concurrencies = (1, 4) if matrix else (int(os.environ.get('DSV4_REFERENCE_CONCURRENCY', '1')),)
                for concurrency in concurrencies:
                    phase = fixture['label'] + ('C'+str(concurrency) if matrix else '') + 'R' + str(repeat)
                    if concurrency not in (1, 4):
                        raise ValueError('Reference supports only controlled c1/c4')
                    control=capture_control(phase,concurrency,matrix,focus,deferred)
                    temporary = directory / 'enabled.next'
                    temporary.write_text(json.dumps(control))
                    temporary.replace(directory / 'enabled.json')
                    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                        results = list(pool.map(lambda _: request(fixture['prompt_ids'], len(fixture['token_ids'])), range(concurrency)))
                    if any(result['token_ids'] != fixture['token_ids'] for result in results):
                        raise RuntimeError('Native teacher forcing did not reproduce fixture')
                    output.append(dict(phase=phase, prompt_ids=fixture['prompt_ids'], results=results,
                        concurrency=concurrency))
                    (directory / 'enabled.json').unlink(missing_ok=True)
    finally:
        (directory / 'enabled.json').unlink(missing_ok=True)
    packets = list(directory.glob('native-*.pt'))
    if deferred and packets:
        raise RuntimeError('Deferred timing discriminator must not enable blocking native captures')
    if not deferred and len(packets) < 12:
        raise RuntimeError('Target-only reference lacks expected native captures')
    if matrix:
        layers={int(path.name.split('stage-L',1)[1].split('-',1)[0])
                for path in Path(os.environ['DSV4_STAGE_DIR']).glob('stage-L*-layer_output-*.pt')}
        if layers != set(range(43 if focus is None or deferred else focus+1)) or len(output) != 8:
            raise RuntimeError('Incomplete corrected target matrix or full-layer capture')
    if matrix and focus is not None and os.environ.get('DSV4_MOE_SUBSTAGE_DIR'):
        sub=list(Path(os.environ['DSV4_MOE_SUBSTAGE_DIR']).glob('stage-L%d-*.pt'%focus))
        observed={path.name.split('stage-L',1)[1].split('-',1)[1].rsplit('-b',1)[0] for path in sub}
        required={'router_output','route_ids','route_weights','shared_output','routed_output',
            'collective0_input','collective0_output'}
        if not required<=observed:
            raise RuntimeError('Required L%d MoE substages not observed: %s'%(focus,sorted(required-observed)))
    with (OUT / 'target-reference-outputs.json').open('x') as stream:
        json.dump(dict(outputs=output, packet_count=len(packets),native_capture_enabled=not deferred,
            stage_capture_mode='deferred_gpu_clone' if deferred else 'blocking_cpu',
            qualification='Diagnostic forced-token histories, NOT natural retrieval or performance'), stream, indent=2)
    print('TARGET_REFERENCE_DIAGNOSTIC_COMPLETE', len(packets), flush=True)


if __name__ == '__main__':
    main()
