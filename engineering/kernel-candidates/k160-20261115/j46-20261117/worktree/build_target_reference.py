"""Prepare one sealed, target-only teacher-forced diagnostic boot, never launch."""
import hashlib
import json
from pathlib import Path
import sys

import torch

from prepare_recovery_guard import derive, EXPECTED_TEMPLATE_SHA
from shutdown_window import guarded_wrapper, require_window
from shutdown_window import current_guarded_wrapper, require_current_window

HERE = Path(__file__).resolve().parent
ROOT = Path('/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-recovery-20261027')
HANDOFF = ROOT / 'fast-correct-dspark-20261104'
PYTHON = '/opt/deepseek-v41/venv/bin/python'
sys.path.insert(0, str(ROOT))
from fingerprint import collect, sha


def main():
    revision = sys.argv[1] if len(sys.argv) > 1 else 'kerneltargetref2'
    current_window = '--current-window' in sys.argv[2:]
    corrected_target = '--corrected-target' in sys.argv[2:]
    single_query_native = '--single-query-native' in sys.argv[2:]
    focus=int(sys.argv[sys.argv.index('--focus-layer')+1]) if '--focus-layer' in sys.argv[2:] else None
    deferred_stages='--defer-stages' in sys.argv[2:]
    moe_substages='--moe-substages' in sys.argv[2:]
    deterministic_kchunk='--deterministic-kchunk' in sys.argv[2:]
    dense_bf16_reference='--dense-bf16-reference' in sys.argv[2:]
    wo_b_rankstack='--wo-b-rankstack' in sys.argv[2:]
    generic_dense_reference='--generic-dense-bf16-reference' in sys.argv[2:]
    if moe_substages and (not corrected_target or focus is None):
        raise ValueError('MoE substage capture requires corrected target and explicit focus layer')
    if deterministic_kchunk and not corrected_target:
        raise ValueError('Deterministic K-chunk reduction requires the corrected target matrix')
    if deferred_stages and not corrected_target:
        raise ValueError('Deferred timing discriminator requires explicit corrected target')
    if focus is not None and (not corrected_target or not 0<=focus<43):
        raise ValueError('Focus layer0..42 requires corrected target matrix')
    if single_query_native and not corrected_target:
        raise ValueError('Single-query native matrix requires explicit corrected eager target')
    if not revision.isalnum() or not revision.startswith(('kerneltargetref','kerneltargetstage')):
        raise ValueError('Use unique alphanumeric kerneltargetref revision')
    arm = 'kernel-' + revision + '-T'
    budget = 900 if revision.startswith('kerneltargetstage') and revision not in {
        'kerneltargetstage1','kerneltargetstage2','kerneltargetstage3','kerneltargetstage4'} else 1500
    unit_seconds=None
    if revision in {'kerneltargetstage7','kerneltargetstage8','kerneltargetstage9','kerneltargetstage10'}:
        budget=600
        unit_seconds=1200
    if revision=='kerneltargetstage10':
        budget=400
        unit_seconds=1000
    if current_window:
        budget=1200 if corrected_target else 600
        unit_seconds=budget+600
        require_current_window(budget, unit_seconds=unit_seconds)
    else:
        require_window(budget,unit_seconds=unit_seconds)
    old = HANDOFF / 'kernel-kernelphyskv1-E'
    outputs = json.loads((old/'physical-pilot-outputs.json').read_text())['outputs']
    fixtures = {}
    for label, packet_phase in (('Primes', 'Arithmetic'), ('Arithmetic', 'Concurrent')):
        phase = next(o for o in outputs if o['phase'] == label)
        prompt = phase['prompt_ids'][0]
        accepted = phase['results'][0]['token_ids']
        packet_path = old/'physical'/f'native-r0-L42-{packet_phase}-0.pt'
        packet = torch.load(packet_path, map_location='cpu', weights_only=True)
        base = int(packet['positions'][0])
        assert len(prompt) <= base <= len(prompt)+len(accepted)
        combined = (prompt + accepted)[:base] + packet['input_ids'].tolist()
        for i, position in enumerate(packet['positions'].tolist()):
            assert hashlib.sha256(json.dumps(combined[:position]).encode()).hexdigest() == packet['input_prefix_sha256'][i]
        key = hashlib.sha256(json.dumps(prompt).encode()).hexdigest()
        fixtures[key] = dict(label=label, prompt_ids=prompt,
            token_ids=combined[len(prompt):]+[0],
            emitted_original_tokens=len(accepted), source_packet=str(packet_path),
            source_packet_sha256=sha(packet_path),
            note='Includes terminal speculative inputs beyond original user max_tokens for operand diagnosis; not all were accepted or emitted')
    fixture_path = HANDOFF/(revision+'-fixtures.json')
    with fixture_path.open('x') as stream:
        json.dump(dict(by_prompt_sha256=fixtures), stream, indent=2)
    template = json.loads((HANDOFF/'queue-boundary43-cold-kernelphyskv1.json').read_text())['experiments'][0]
    env = dict(template['env'])
    env.update(DS_WIDTH='0', FAST_ARM='T', VLLM_DSV4_DSPARK_FULL_DRAFT='0',
        DSV4_FORCE_HISTORY_FILE=str(fixture_path),
        DSV4_PHYSICAL_KV_DIR=str(HANDOFF/arm/'physical'),
        DSV4_ACCEPTANCE_TRACE_DIR=str(HANDOFF/arm/'traces'))
    if revision == 'kerneltargetref3':
        env['DSV4_REFERENCE_CONCURRENCY'] = '4'
    if corrected_target:
        env.update(EAGER='1', DSV4_CANONICAL_MOE_TP_REDUCE='1',
            DSV4_CANONICAL_ATTN_TP_REDUCE='1', DSV4_REFERENCE_MATRIX='1',
            DSV4_STAGE_DIR=str(HANDOFF/arm/'stages'))
    if single_query_native:
        env['DSV4_SINGLE_QUERY_NATIVE_DECODE']='1'
    if focus is not None:
        env['DSV4_REFERENCE_FOCUS_LAYER']=str(focus)
    if moe_substages:
        # Focus-layer MoE substage discriminator: the routed-expert module is only
        # intercepted when DSV4_MOE_PROBE_DIR is set, and substage capture needs
        # DSV4_MOE_SUBSTAGE_DIR; native repeats disabled, no blocking native captures.
        env.update(DSV4_MOE_PROBE_DIR=str(HANDOFF/arm/'native-probes'),
            DSV4_MOE_SUBSTAGE_DIR=str(HANDOFF/arm/'moe-substages'),
            DSV4_MOE_NATIVE_REPEATS='0',DSV4_MOE_COLLECTIVE_PROBE='1')
    if deferred_stages:
        env['DSV4_REFERENCE_DEFER_STAGE']='1'
    if deterministic_kchunk:
        # Bit-reproducible expert GEMM: issue the MXFP4 kernel once per
        # 256-element K chunk (grid.z==1, single writer per output row) and sum
        # the chunks in fixed order. See rdna2_mxfp4_moe._mxfp4_fp8_gemm_deterministic.
        env['VLLM_DSV4_MOE_DETERMINISTIC_KCHUNK']='1'
    if dense_bf16_reference:
        # Route dense W8A16 (wo_b and friends) through the deterministic
        # reference path instead of the atomic split-K kernel.
        env['VLLM_RDNA2_DENSE_BF16_REFERENCE']='1'
    if wo_b_rankstack:
        # Deterministic rank-ordered emulated all-gather + fixed-order sum for
        # the attention output projection, instead of the plain_fp32 RCCL path.
        env['VLLM_DSV4_WO_B_REDUCE_MODE']='rankstack'
    if generic_dense_reference:
        # Force BlockScaledMMLinearKernel (used by wo_b) onto its torch.mm
        # reference path, bypassing the tile/atomic kernels entirely.
        env['VLLM_DSV4_GENERIC_DENSE_BF16_REFERENCE']='1'
    spec = json.loads((HANDOFF/'diag-B-boot.json').read_text())
    assert '--speculative-config' not in spec['server_command']
    spec['server_command'].append('--enable-trace-replay')
    spec['gates'] = [dict(id='provenance', required=True, timeout_seconds=90,
        command=[PYTHON, '-B', str(HERE/'gpu_provenance.py')]),
        dict(id='target_reference', required=True, timeout_seconds=300,
         command=[PYTHON, '-B', str(HERE/'target_reference_client.py')])]
    if corrected_target:
        offset=spec['server_command'].index('--compilation-config')
        del spec['server_command'][offset:offset+2]
        spec['server_command'].append('--enforce-eager')
        spec['gates'][1]['timeout_seconds']=480
    if revision.startswith('kerneltargetstage'):
        # Correctness isolation only: make Python stage probes observable.
        # This is not a new performance graph geometry or a promoted config.
        command=spec['server_command']
        offset=command.index('--compilation-config')
        del command[offset:offset+2]
        command.append('--enforce-eager')
        env.update(EAGER='1',DSV4_STAGE_DIR=str(HANDOFF/arm/'stages'))
        if revision!='kerneltargetstage1':
            env['DSV4_MOE_PROBE_DIR']=str(HANDOFF/arm/'native-probes')
        if revision not in {'kerneltargetstage1','kerneltargetstage2','kerneltargetstage3'}:
            env.update(DSV4_MOE_SUBSTAGE_DIR=str(HANDOFF/arm/'moe-substages'),DSV4_MOE_NATIVE_REPEATS='0')
        if revision in {'kerneltargetstage6','kerneltargetstage7','kerneltargetstage8','kerneltargetstage9','kerneltargetstage10','kerneltargetstage11'}:
            env['DSV4_MOE_COLLECTIVE_PROBE']='1'
        if revision in {'kerneltargetstage7','kerneltargetstage8','kerneltargetstage9','kerneltargetstage10','kerneltargetstage11'}:
            env['DSV4_CANONICAL_MOE_TP_REDUCE']='1'
        if revision in {'kerneltargetstage9','kerneltargetstage10','kerneltargetstage11'}:
            env.update(DSV4_CANONICAL_ATTN_TP_REDUCE='1',DSV4_ATTN_COLLECTIVE_PROBE='1')
        if revision in {'kerneltargetstage12','kerneltargetstage13'}:
            for name in ('DSV4_MOE_PROBE_DIR','DSV4_MOE_SUBSTAGE_DIR','DSV4_MOE_COLLECTIVE_PROBE','DSV4_MOE_NATIVE_REPEATS'):
                env.pop(name,None)
            env.update(DSV4_CANONICAL_MOE_TP_REDUCE='1',DSV4_CANONICAL_ATTN_TP_REDUCE='1',
                DSV4_STAGE_RESIDUAL='1')
        spec['gates'][1]['command']=[PYTHON,'-B',str(HERE/'target_stage_client.py')]
    spec_path = HANDOFF/(arm+'-boot.json')
    if budget<=900:
        spec['startup_timeout_seconds']=min(600,budget-120)
        spec['gates'][1]['timeout_seconds']=180
    with spec_path.open('x') as stream:
        json.dump(spec, stream, indent=2)
    files = collect(HERE/'runtime')
    for relative in ('gpu_provenance.py','target_reference_client.py','physical_kv.py',
            'physical_kv_hook.py','physical_probe_hook/sitecustomize.py','short_benchmark.py',
            'target_stage_hook.py','target_stage_client.py','moe_native_probe.py','moe_substage_probe.py',
            'canonical_moe_reduce.py','canonical_native_attention.py'):
        files[str(HERE/relative)] = sha(HERE/relative)
    files[str(HERE/'shutdown_window.py')] = sha(HERE/'shutdown_window.py')
    for path in (fixture_path,spec_path,ROOT/'boot.py',ROOT/'runner.py',
            ROOT.parent/'dsv4-perf-20261023/hook/sitecustomize.py'):
        files[str(path)] = sha(path)
    experiment = dict(id=arm,command=[PYTHON,'-B',str(ROOT/'boot.py'),str(spec_path)],
        cwd=str(ROOT),env=env,files=files,source_seals=[],timeout_seconds=budget-100,
        gpu=True,model_boot=True,required_gates=['provenance','target_reference'],
        qualification_scope='Independent target-only forced-history KV diagnostic; no natural correctness or speed claim')
    with (HANDOFF/('queue-boundary43-cold-'+revision+'.json')).open('x') as stream:
        json.dump(dict(budget_seconds=budget,max_boots=1,state_file='state-'+revision+'.json',
            short_cache_root='/tmp/d4tr1',experiments=[experiment]),stream,indent=2)
    source = (HANDOFF/'wrapper-long.py').read_bytes()
    assert hashlib.sha256(source).hexdigest() == EXPECTED_TEMPLATE_SHA
    with (HANDOFF/('wrapper-'+revision+'.py')).open('x') as stream:
        wrap = current_guarded_wrapper if current_window else guarded_wrapper
        stream.write(wrap(derive(source.decode(),budget),budget,unit_seconds))
    print(json.dumps(dict(revision=revision,budget_seconds=budget,fixtures=len(fixtures),
        RuntimeMaxSec=unit_seconds or budget+1200,ExecStopPost=str(HANDOFF/'restore_c2.sh'))))


if __name__ == '__main__':
    main()
