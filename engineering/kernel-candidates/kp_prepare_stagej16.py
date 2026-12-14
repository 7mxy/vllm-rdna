"""Stage J16: matched correctness+performance windows for eager / PIECEWISE / PIECEWISE+J15 fix,
with optional DSpark. Clean hook chain (no probes).

Usage: prepare_stagej16.py <revision> <c1|c4> <repeats> <extra> [natural|perf|both] <eager|graph|graphfix>

extra:
  eager0   -> cudagraph_mode NONE, no speculative-config
  dspark1  -> cudagraph_mode NONE, speculative-config dspark num_speculative_tokens=1
  dspark2  -> cudagraph_mode NONE, speculative-config dspark num_speculative_tokens=2
  dspark3  -> cudagraph_mode NONE, speculative-config dspark num_speculative_tokens=3

Builds a fresh queue/boot/wrapper under the handoff dir and a PREPARATION receipt.
Does NOT execute anything.
"""
import copy
import json
import os
from pathlib import Path
import sys

HERE = Path('/opt/deepseek-v41/splitk')
ROOT = Path('/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-recovery-20261027')
HANDOFF = ROOT / 'fast-correct-dspark-20261104'
PRIMARY = Path('/opt/deepseek-v41/historical-projects/dsv4-fast-correct-dspark-20261104')
QUAL = Path('/opt/deepseek-v41/historical-projects/dsv4-firstdiv-control-fix/dsv4-qual-20261103')
sys.path.insert(0, str(ROOT))
from fingerprint import sha

REVISION = sys.argv[1]
MODE = sys.argv[2]
REPEATS = int(sys.argv[3])
EXTRA = sys.argv[4]
SCOPE = sys.argv[5] if len(sys.argv) > 5 else 'both'
EXEC = sys.argv[6] if len(sys.argv) > 6 else 'eager'
STABLE = len(sys.argv) > 7 and sys.argv[7] == 'stable'
MNBT = int(sys.argv[8]) if len(sys.argv) > 8 and sys.argv[8] != '-' else None
OVERRIDES = dict(kv.split('=', 1) for kv in sys.argv[9].split(',') if kv) if len(sys.argv) > 9 else {}
UNSET = [k for k, v in OVERRIDES.items() if v == '__unset__']
B43 = ROOT / 'claude-performance'
COMP = {'eager': {'cudagraph_mode': 'NONE'},
        'graph': {'cudagraph_mode': 'PIECEWISE', 'cudagraph_capture_sizes': [1, 2, 4, 8]},
        'graphfix': {'cudagraph_mode': 'PIECEWISE', 'cudagraph_capture_sizes': [1, 2, 4, 8]},
        'graphfix2': {'cudagraph_mode': 'PIECEWISE', 'cudagraph_capture_sizes': [1, 2, 4, 8]},
        'eagerfp': {'cudagraph_mode': 'NONE'},
        'eagernorm': {'cudagraph_mode': 'NONE'},
        'graphfix3': {'cudagraph_mode': 'PIECEWISE', 'cudagraph_capture_sizes': [1, 2, 4, 8]},
        'graphfix3sel': {'cudagraph_mode': 'PIECEWISE', 'cudagraph_capture_sizes': [1, 2, 4, 8]}}
PORT = '18321'
if os.environ.get('KP_CAPTURE_SIZES'):  # JSON list, e.g. [1,2,4,8,12,16]; graph modes only
    for _mode in COMP.values():
        if 'cudagraph_capture_sizes' in _mode:
            _mode['cudagraph_capture_sizes'] = [int(x) for x in json.loads(os.environ['KP_CAPTURE_SIZES'])]
PYTHON = '/opt/deepseek-v41/venv/bin/python'
BASE_ROW = 'queue-boundary43-cold-splitkstagedcomplete1.json'
BASE_BOOT = 'stagej6-stagej6d1-boot.json'
BASE_WRAPPER = 'wrapper-base-j20.py'

SPEC = {'eager0': None, 'dspark1': 1, 'dspark2': 2, 'dspark3': 3, 'dspark4': 4}


def create(path, value):
    with path.open('x') as stream:
        if isinstance(value, str):
            stream.write(value)
        else:
            json.dump(value, stream, indent=2)


def main():
    if not REVISION.isalnum() or not REVISION.startswith('j16'):
        raise ValueError('j16<alnum> revision required')
    if MODE not in ('c1', 'c4'):
        raise ValueError('c1|c4 required')
    if EXTRA not in SPEC:
        raise ValueError('extra must be one of ' + ','.join(SPEC))
    if EXEC not in COMP:
        raise ValueError('exec eager|graph|graphfix')
    if SCOPE not in ('natural', 'perf', 'both', 'tf', 'tfperf', 'all'):
        raise ValueError('scope natural|perf|both|tf|tfperf|all')

    parent = json.loads((HANDOFF / BASE_ROW).read_text())
    row = copy.deepcopy(parent['experiments'][0])
    row['id'] = 'retrieval-' + REVISION
    row['requires'] = []

    boot = json.loads((HANDOFF / BASE_BOOT).read_text())
    server_command = []
    raw = boot['server_command']
    index = 0
    while index < len(raw):
        if raw[index] == '--port':
            index += 2
            continue
        server_command.append(raw[index])
        index += 1
    server_command += ['--port', PORT]
    i = server_command.index('--compilation-config')
    server_command[i + 1] = json.dumps(COMP[EXEC])
    if '--speculative-config' in server_command:
        s = server_command.index('--speculative-config')
        del server_command[s:s + 2]
    if SPEC[EXTRA] is not None:
        server_command += ['--speculative-config',
                           json.dumps({'method': 'dspark', 'num_speculative_tokens': SPEC[EXTRA]})]
    if MNBT is not None:
        j = server_command.index('--max-num-batched-tokens')
        server_command[j + 1] = str(MNBT)
    # kernel-perf additions (env, default off): KP_MAX_MODEL_LEN=<n> overrides --max-model-len;
    # KP_CTXQ_TARGETS=<a,b,c> appends the long-context retrieval gate (ctx_quality_probe.py, natural-text haystack).
    if os.environ.get('KP_MAX_MODEL_LEN'):
        j = server_command.index('--max-model-len')
        server_command[j + 1] = str(int(os.environ['KP_MAX_MODEL_LEN']))
    if os.environ.get('KP_KV_BYTES'):  # override --kv-cache-memory-bytes (test only)
        j = server_command.index('--kv-cache-memory-bytes')
        server_command[j + 1] = str(int(float(os.environ['KP_KV_BYTES'])))
    if os.environ.get('KP_HF_OVERRIDES'):  # e.g. {"index_topk": 2048}
        json.loads(os.environ['KP_HF_OVERRIDES'])
        server_command += ['--hf-overrides', os.environ['KP_HF_OVERRIDES']]
    if os.environ.get('KP_SERVER_ARGS'):  # JSON list of extra server arguments, e.g. tool-calling flags
        server_command += [str(x) for x in json.loads(os.environ['KP_SERVER_ARGS'])]
    if os.environ.get('KP_PREFIX_CACHE'):  # production runs --no-enable-prefix-caching
        j = server_command.index('--no-enable-prefix-caching')
        server_command[j] = '--enable-prefix-caching'
    boot['server_command'] = server_command
    boot['server_cwd'] = os.environ.get('KP_SERVER_CWD', str(HERE / 'runtime'))
    boot['health_url'] = f'http://127.0.0.1:{PORT}/health'
    boot['startup_seconds'] = 900
    gates = [
        dict(id='provenance', command=[PYTHON, '-B', str(PRIMARY / 'gpu_provenance.py')], timeout_seconds=120,
             **({'required': False} if os.environ.get('KP_PROVENANCE_OPTIONAL') else {})),  # candidate-binary test: attest but don't block
        dict(id='correctness_hooks', command=[PYTHON, '-B', str(PRIMARY / 'correctness_admission.py')], timeout_seconds=120,
             **({'required': False} if OVERRIDES else {})),  # ablations deliberately violate the sealed flag set
    ]
    if SCOPE in ('natural', 'both', 'all'):
        natural_client = HERE / 'stagej19_natural_client.py' if OVERRIDES else PRIMARY / 'natural_retrieval_client.py'
        gates.append(dict(id='natural', required=False, timeout_seconds=1600,
                          command=[PYTHON, '-B', str(natural_client)]))
    if SCOPE in ('tf', 'tfperf', 'all'):
        gates.append(dict(id='j17_tf', required=False, timeout_seconds=3200,
                          command=[PYTHON, '-B', str(HERE / 'stagej17_tf_client.py')]))
    if SCOPE in ('perf', 'both', 'tfperf', 'all'):
        gates.append(dict(id='stageh_dspark', timeout_seconds=900,
                          command=[PYTHON, '-B', str(HERE / 'stageh_dspark_client.py')]))
    if os.environ.get('KP_CTXQ_TARGETS'):
        gates.append(dict(id='kp_ctx', required=False, timeout_seconds=3300,
                          command=[PYTHON, '-B', str(ROOT / 'ctx_quality_probe.py')]))
    if os.environ.get('KP_CC_SCENARIOS'):
        gates.append(dict(id='kp_cc', required=False, timeout_seconds=3500,
                          command=[PYTHON, '-B', '/opt/deepseek-v41/kernels/tools/ctx_conc_gate.py']))
    if os.environ.get('KP_TOOL_GATE'):
        gates.append(dict(id='kp_tools', required=False, timeout_seconds=600,
                          command=[PYTHON, '-B', '/opt/deepseek-v41/kernels/tools/tool_call_gate.py']))
    if os.environ.get('KP_C1C4_GATE'):
        gates.append(dict(id='kp_c1c4', required=False, timeout_seconds=900,
                          command=[PYTHON, '-B', '/opt/deepseek-v41/kernels/tools/c1_vs_c4.py',
                                   'http://127.0.0.1:' + PORT, '{out}/kp-c1-vs-c4.json']))
    if os.environ.get('KP_PREFIX_GATE'):
        gates.append(dict(id='kp_prefix', required=False, timeout_seconds=1500,
                          command=[PYTHON, '-B', '/opt/deepseek-v41/kernels/tools/prefix_cache_gate.py',
                                   'http://127.0.0.1:' + PORT, '{out}/kp-prefix-cache.json']))
    if os.environ.get('KP_DDP_GATE'):
        gates.append(dict(id='kp_ddp', required=False, timeout_seconds=900,
                          command=[PYTHON, '-B', '/opt/deepseek-v41/kernels/tools/decode_during_prefill_gate.py',
                                   'http://127.0.0.1:' + PORT, '{out}/kp-decode-during-prefill.json']))
    if os.environ.get('KP_EXACT_DIFF'):
        gates.append(dict(id='kp_exact', required=False, timeout_seconds=600,
                          command=[PYTHON, '-B', '/opt/deepseek-v41/kernels/tools/exact_diff_probe.py', 'http://127.0.0.1:' + PORT]))
    if os.environ.get('KP_SPEC_PILOT'):
        gates.append(dict(id='kp_spec', required=False, timeout_seconds=2400,
                          command=[PYTHON, '-B', '/opt/deepseek-v41/kernels/tools/spec_accept_pilot.py', 'http://127.0.0.1:' + PORT]))
    if os.environ.get('KP_PC_GATE'):
        gates.append(dict(id='kp_pc', required=False, timeout_seconds=600,
                          command=[PYTHON, '-B', '/opt/deepseek-v41/kernels/tools/prefix_cache_exact_gate.py', 'http://127.0.0.1:' + PORT]))
    if os.environ.get('KP_REAL_GATE'):
        gates.append(dict(id='kp_real', required=False, timeout_seconds=600,
                          command=[PYTHON, '-B', '/opt/deepseek-v41/kernels/tools/real_decode_probe.py',
                                   'http://127.0.0.1:' + PORT]))
    if os.environ.get('KP_C3_GATE'):
        gates.append(dict(id='kp_c3', required=False, timeout_seconds=1200,
                          command=[PYTHON, '-B', '/opt/deepseek-v41/kernels/tools/real_c3_probe.py',
                                   'http://127.0.0.1:' + PORT, '{out}/kp-real-c3.json', 'both']))
    boot['gates'] = gates
    boot_path = HANDOFF / f'stagej16-{REVISION}-boot.json'
    if boot_path.exists():
        raise RuntimeError('boot spec exists; choose a fresh revision')
    create(boot_path, boot)

    arm_out = HANDOFF / ('retrieval-' + REVISION)
    env = row['env']
    env.update(FAST_ARM=REVISION, NATURAL_ARM_KIND='corrected', NATURAL_MODE=MODE,
               NATURAL_REPEATS=str(REPEATS), QUAL_LABEL=REVISION, QUAL_MODE=MODE,
               QUAL_FLAG='1', QUAL_BASE='http://127.0.0.1:' + PORT, QUAL_SKIP_PROVENANCE='1',
               QUAL_KEYS='MERIDIAN-48271,ORCHARD-71539', QUAL_TIMEOUT='1600',
               DSV4_CORRECTNESS_PROOF_DIR=str(arm_out / 'correctness-proofs'), PORT=PORT,
               FAST_BASE='http://127.0.0.1:' + PORT)
    # Cleanest hook chain: correctness_hook only (no trace/probe/overhead).
    keep = [p for p in env['PYTHONPATH'].split(':')
            if 'staged_effective_hook' not in p and 'stagei_shared_hook' not in p
            and 'stagej_graph_hook' not in p and 'stagej7_mem_hook' not in p]
    hook = {'eager': str(PRIMARY / 'correctness_hook'), 'graph': str(HERE / 'stagej_graph_hook'),
            'graphfix': str(HERE / 'stagej16_fix_hook'), 'graphfix2': str(HERE / 'stagej16_fix2_hook'),
            'eagerfp': str(HERE / 'stagej18_fp_hook'),
            'eagernorm': str(HERE / 'stagej18_norm_hook'),
            'graphfix3': str(HERE / 'stagej18_fix3_hook'),
            'graphfix3sel': str(HERE / 'stagej19_fix3sel_hook')}[EXEC]
    env['PYTHONPATH'] = ':'.join(dict.fromkeys([hook] + keep + [str(HERE)]))
    if EXEC in ('graph', 'graphfix', 'graphfix2', 'graphfix3', 'graphfix3sel'):
        env['DSV4_STAGEJ_GRAPH'] = '1'
        env['DSV4_STAGEJ_GRAPH_PATCHES'] = 'both'
    if EXEC in ('graphfix', 'graphfix2', 'graphfix3', 'graphfix3sel'):
        env['DSV4_STAGEJ15_SCOPE_FIX'] = '1'
    if EXEC in ('graphfix2', 'graphfix3', 'graphfix3sel'):
        env['DSV4_STAGEJ15_INDEXER_FLATTEN'] = '1'
    if EXEC in ('graphfix3', 'graphfix3sel'):
        env['DSV4_STAGEJ18_NORM_BI'] = '1'
    if EXEC == 'eagernorm':
        env['DSV4_STAGEJ18_NORM_BI'] = '1'
    if EXEC == 'eagerfp':
        env['DSV4_STAGEJ18_FP'] = '1'
        env['J17_KEYS'] = 'MERIDIAN-48271'  # second request killed a worker twice with the probe on
        env['DSV4_STAGEJ18_STAGES'] = 'attn_in,attn_out,post_attn,ffn_pre,ffn_in,ffn_out,layer_output'
        # 3+ stages on all 43 layers killed a worker at ~24K tokens (likely VRAM headroom); target the
        # independent-divergence layers found in j16fr512/j16fs384 plus their predecessors.
        env['DSV4_STAGEJ18_LAYERS'] = '0,1,3,4,5,20,21'
    if OVERRIDES:
        env['J19_ABLATION_SKIP_ADMISSION'] = '1'
    if STABLE:
        # boundary43 prefill exact-tie policy (lowest index), batch-shape independent
        env['VLLM_DSV4_INDEXER_PREFILL_STABLE_TOPK'] = '1'
        env['VLLM_DSV4_INDEXER_PREFILL_STABLE_TOPK_ROWS'] = '512'
        env['VLLM_DSV4_CANONICAL_PREFILL_INDICES'] = '1'
        env['PYTHONPATH'] = env['PYTHONPATH'] + ':' + str(B43)
    env['VLLM_DSV4_MOE_DETERMINISTIC_SPLITK'] = '0'
    env.pop('DSV4_SPLITK_SELECTIVE', None)
    env.pop('DSV4_SPLITK_SELECTIVE_TOKENS', None)
    env['VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD'] = '0'
    env['VLLM_DSV4_DSPARK_FULL_DRAFT'] = '0'
    env['DSV4_STAGEH_TP_SCOPE_GUARD'] = '1'
    env['DSV4_STAGEH_TP_SCOPE_GUARD_LOG'] = '0'
    # Overrides LAST so template defaults above cannot silently undo them
    # (bug before 2026-11-09 17:05: SPLITK and SHARED_EXPERTS_STREAM overrides were reset).
    if os.environ.get('KP_CTXQ_TARGETS'):
        env['CTXQ_TARGETS'] = os.environ['KP_CTXQ_TARGETS']
        env['PROBE_BASE'] = 'http://127.0.0.1:' + PORT
    if os.environ.get('KP_CC_SCENARIOS'):
        env['KP_CC_SCENARIOS'] = os.environ['KP_CC_SCENARIOS']
        env['PROBE_BASE'] = 'http://127.0.0.1:' + PORT
    if os.environ.get('KP_TOOL_GATE'):
        env['PROBE_BASE'] = 'http://127.0.0.1:' + PORT
    for k, v in OVERRIDES.items():
        if v == '__unset__':
            env.pop(k, None)
        else:
            env[k] = v

    row.update(command=[PYTHON, '-B', str(ROOT / 'boot.py'), str(boot_path)],
               cwd=str(ROOT), timeout_seconds=4200, gpu=True, model_boot=True,
               source_seals=[], run_receipt=True, revision=REVISION,
               required_gates=['provenance'] + ([] if OVERRIDES else ['correctness_hooks']),
               qualification_scope=f'Stage J16 {EXEC} {EXTRA} ({MODE}) correctness+perf; corrected, DSpark={"off" if SPEC[EXTRA] is None else SPEC[EXTRA]}')
    files = dict(row['files'])
    for path in [PRIMARY / 'natural_retrieval_client.py', PRIMARY / 'correctness_runtime.py',
                 PRIMARY / 'correctness_admission.py', PRIMARY / 'correctness_hook/sitecustomize.py',
                 HERE / 'stageh_dspark_client.py', PRIMARY / 'phase1_benchmark.py',
                 HERE / 'stagej_graph_install.py', HERE / 'stageh_canonical_tp.py', HERE / 'stagej_canonical_mla.py',
                 HERE / 'stagej15_scope_fix.py', HERE / 'stagej16_fix_hook/sitecustomize.py',
                 HERE / 'stagej_graph_hook/sitecustomize.py', HERE / 'stagej15_indexer_fix.py',
                 HERE / 'stagej16_fix2_hook/sitecustomize.py', B43 / 'boundary43_stable_topk_local.py',
                 HERE / 'stagej17_tf_client.py', HERE / 'stagej19_natural_client.py', HERE / 'stagej18_prefill_fp.py',
                 HERE / 'stagej18_fp_hook/sitecustomize.py', HERE / 'test_stagej18_fp_cpu.py',
                 HERE / 'stagej18_norm_bi.py', HERE / 'stagej18_norm_hook/sitecustomize.py',
                 HERE / 'test_stagej18_norm_bi_cpu.py', HERE / 'stagej18_fix3_hook/sitecustomize.py',
                 HERE / 'stagej19_fix3sel_hook/sitecustomize.py', HERE / 'stagej7_selective.py',
                 boot_path, ROOT / 'boot.py', ROOT / 'runner.py']:
        files[str(path)] = sha(path)
    for name in ('qual_client.py', 'TOPK-MODEL-FIXTURES.json'):
        files[str(QUAL / name)] = sha(QUAL / name)
    # Explicit candidate hook/library closure, without modifying old arm seals.
    # PYTHONPATH overrides alone do not add these dependencies to the template.
    for extra_path in json.loads(os.environ.get('KP_EXTRA_SEAL_FILES', '[]')):
        path = Path(extra_path)
        if not path.is_absolute() or not path.is_file():
            raise ValueError('Extra seal must name an existing absolute file: ' + str(path))
        files[str(path)] = sha(path)
    files = {p: (sha(Path(p)) if os.path.exists(p) else v) for p, v in files.items()}
    row['files'] = files

    queue = dict(budget_seconds=4800, max_boots=1,
                 state_file='state-' + REVISION + '.json',
                 short_cache_root='/tmp/d4' + REVISION, experiments=[row])
    target = HANDOFF / ('queue-boundary43-cold-' + REVISION + '.json')
    create(target, queue)
    wrapper = HANDOFF / ('wrapper-' + REVISION + '.py')
    create(wrapper, (HANDOFF / BASE_WRAPPER).read_text())

    receipt = dict(revision=REVISION, mode=MODE, repeats=REPEATS, extra=EXTRA, scope=SCOPE,
                   queue=str(target), queue_sha256=sha(target), wrapper=str(wrapper),
                   wrapper_sha256=sha(wrapper), boot=str(boot_path), source_files=len(files),
                   gates=[g['id'] for g in gates], port=PORT,
                   cudagraph=COMP[EXEC], exec=EXEC, stable_prefill_topk=STABLE, max_num_batched_tokens=MNBT, env_overrides=OVERRIDES, dspark=SPEC[EXTRA],
                   fixture_sha256=sha(QUAL / 'TOPK-MODEL-FIXTURES.json'),
                   evaluator_sha256=sha(QUAL / 'qual_client.py'))
    create(HERE / ('STAGEJ16-PREPARATION-' + REVISION + '.json'), receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
