"""Render and gate the locked DFly2 serving arm. Default operation is CPU-only."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


LAB = Path(__file__).resolve().parents[1]
DFLY = LAB.parents[1]
FORK = Path('/opt/deepseek-v41/vllm-rdna')
ANGEL = DFLY / 'AngelSpec'
ANGEL_CONFIG = ANGEL / 'angelspec/config/dfly2_dsv41_flash_draft_config.json'
WEIGHTS = DFLY / 'DS-V4.1-Flash-DFly2-B6'
TARGET = Path('/opt/deepseek-v41/model-storage/models/V41-IQ2XS-hybrid-local')
COMBO = Path('/opt/deepseek-v41/launchers')
FROZEN = Path('/opt/deepseek-v41/frozen')
HARNESS = Path('/opt/deepseek-v41/kernels/kp_v41/arm0/window_tune.sh')
RUNNER = FORK / 'vllm/v1/worker/gpu/model_runner.py'
LOCK = Path('/tmp/dsv4-v620-performance.lock')
RESULTS = LAB / 'results'
ARMS = {'target0': 0, 'dspark3': 3, 'dspark3-match': 3, 'dspark4': 4, 'dspark5': 5, 'dfly2-3': 3, 'dfly2-4': 4, 'dfly2-5': 5, 'dfly2-5n': 5, 'dspark5n': 5, 'dspark3n': 3, 'dspark5g': 5, 'dspark3g': 3, 'dfly2-5s': 5, 'dfly2-5t': 5}
# Depth-3 DFly2 eager arms for the matched d3/d5 verification-cost matrix:
# native exact attention, functional DFly2 hooks, iqcache hook chain restored.
GRAPH_TARGETS = {'dfly2-3g': 3, 'dfly2-5g': 5, 'dfly2-5a': 5,
                 # Combined target-graph + eager private-TP drafter, and the
                 # replay-width discriminator (MAXROWS=6 disables replay >6).
                 'dfly2-3gp': 3, 'dfly2-5gp': 5, 'dfly2-5g-rm6': 5,
                 # Minimal-capture graph arms: capture ONLY the emitted d3
                 # widths {4, 8} instead of the stock [1,2,4,8,12,16] union.
                 # -gm is the single-variable control against dfly2-3g;
                 # -gpm adds private TP and is the KV-recovery candidate
                 # against dfly2-3gp. Widths outside {4,8} (C3/C4 decode,
                 # tiny prefills) fall back to eager piecewise execution.
                 'dfly2-3gm': 3, 'dfly2-3gpm': 3}
MATRIX_ARMS = {'dfly2-3n': 3, 'dfly2-3s': 3, **GRAPH_TARGETS}
ARMS.update(MATRIX_ARMS)
PRIVATE_TP = {'dfly2-5p': 5, 'dfly2-3p': 3, 'dfly2-5gp': 5, 'dfly2-3gp': 3,
              'dfly2-3gpm': 3}
ARMS.update(PRIVATE_TP)
# Arms that get the native fixed-split sparse-MLA reduction (width-4 geometry).
NATIVE_ATTN_ARMS = ('dfly2-5n', 'dfly2-5s', 'dfly2-5t', 'dspark5n', 'dspark3n',
                    'dspark5g', 'dspark3g') + tuple(MATRIX_ARMS)
KP_ATTN_LIB = Path('/opt/deepseek-v41/kernels/kp_attn/build/ka3/kp_attn_ka3.so')
REVISIONS = {
    # Isolated continuation branch commit preserving the prior-session lab
    # artifacts (branch qwen/continuation-20261214); later edits stay dirty and
    # are recorded per-file in every receipt via `sources`.
    LAB.parent: 'a97c88319ce9771b69e77cf20d890c67c6d10b70',
    FORK: '9031c79a047b54d19e96b2105c74e7c45fa3be1e',
    ANGEL: '9f11dd0450c44ec5a0a7c18eb35f8a8565fb52ee',
}
PINS = {
    COMBO / 'cand3_lowram_sc4k_prefix.sh': 'ec51e43a737beb6fa0e7f3748e1384140ca51c03498f77508702f54b458af879',
    COMBO / 'serve_v41_iq.sh': '0b737adef627d9f0c96b8dc17f0d9833b7a043c2da0264d1b6d03c64ad621191',
    RUNNER: '59eb358fc076fbe9fcc1f875605091c0c0353d28900a53084289753d2db23006',
    HARNESS: '015ce8462d86d1d0d05a8ea3c4d70d28591491f133fea178c60082fb5ed2af5c',
    TARGET / 'config.json': 'f8186787df03eead2cce37e9c2c0d06762820ebdcbd3abbc404ece6fb6572049',
    WEIGHTS / 'config.json': '0d53324203ab18c69927da96aa27566195602b9ab0aac4867b2819d6a46a051e',
    WEIGHTS / 'model.safetensors.index.json': '7192e8294c56f3a9064d7b3dfa4494dc7486009f3229e98e9c6d0d2fbdaf6786',
    ANGEL_CONFIG: '5efff57b8aa051744aefb652f5335bd2ad63a4d1611a4f2452e2f206ea8fb10c',
    DFLY / 'sha256.actual': 'd7dbd1c248ecbe4afaa42610056b0f5c5774508f3a13c46bc15105e6a87f7735',
}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def checked_inputs():
    for path, expected in PINS.items():
        if digest(path) != expected:
            raise ValueError(f'pinned input drift: {path}')
    revisions = {}
    for root, expected in REVISIONS.items():
        rev = subprocess.check_output(['/usr/bin/git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
        if rev != expected:
            raise ValueError(f'pinned revision drift: {root}: {rev}')
        revisions[str(root)] = rev
    # Record exact Python sources, including dirty and untracked runtime fixes.
    sources = {}
    trees = (LAB, FORK / 'vllm', ANGEL / 'angelspec', FROZEN)
    for root in trees:
        paths = sorted(p for p in root.rglob('*.py') if p.is_file() and 'results' not in p.relative_to(root).parts)
        h = hashlib.sha256()
        for path in paths:
            h.update(f'{path.relative_to(root)}\0{digest(path)}\n'.encode())
        sources[str(root)] = h.hexdigest()
    for name in ('serve_phase2.sh', 'window_phase2.sh'):
        sources[str(LAB / 'launch' / name)] = digest(LAB / 'launch' / name)
    for path in sorted(set(FROZEN.rglob('*.so')) | set((FORK / 'vllm').rglob('*.so'))):
        if path.is_file():
            sources[str(path)] = digest(path)
    return {'revisions': revisions, 'sources': sources}


def stock_arguments():
    # Evaluate only the pinned scripts under an empty environment, substituting
    # the one final exec with a NUL-delimited argv emitter. No mkdir/cd/serve.
    wrapper = (COMBO / 'cand3_lowram_sc4k_prefix.sh').read_text().splitlines()
    serve = (COMBO / 'serve_v41_iq.sh').read_text().splitlines()
    wrapper = '\n'.join(wrapper[:-1])
    if sum(s.startswith('env -i \\') for s in serve) != 1 or not serve[-1].endswith(' >>"$LOG" 2>&1'):
        raise ValueError('unexpected production launcher structure')
    body = '\n'.join(('C=/unused-phase2-placeholder' if s.startswith('A=') else
                      'phase2_emit \\' if s == 'env -i \\' else
                      s.removesuffix(' >>"$LOG" 2>&1')) for s in serve if not s.startswith('cd '))
    code = "phase2_emit() { printf '%s\\0' \"$@\"; };\n" + wrapper + '\n' + body
    raw = subprocess.check_output(['/bin/bash', '--noprofile', '--norc', '-c', code],
                                  env={'PATH': '/usr/bin:/bin', 'PORT': '18321'})
    fields = raw.decode().removesuffix('\0').split('\0')
    env = {}
    while fields and re.fullmatch(r'[A-Z_][A-Z0-9_]*=.*', fields[0]):
        key, value = fields.pop(0).split('=', 1)
        env[key] = value
    if fields[1:5] != ['-m', 'vllm.entrypoints.cli.main', 'serve', '--model'] or fields[5] != str(TARGET):
        raise ValueError('unexpected stock serve command')
    return env, fields


def arm_config(arm, maxlen, diagnostic, iterprof=False):
    if arm.endswith('-match') and not diagnostic:
        raise ValueError('forced width arms are diagnostic-only')
    if iterprof and not (arm.startswith('dfly2-') or arm in NATIVE_ATTN_ARMS):
        # Fail closed instead of silently dropping the attribution request.
        raise ValueError('--iterprof is only valid for dfly2 and native-attention control arms')
    env, cmd = stock_arguments()
    graph = arm in ('dspark5g', 'dspark3g') or arm in GRAPH_TARGETS
    def replace(flag, value):
        cmd[cmd.index(flag) + 1] = value

    replace('--max-model-len', str(maxlen))
    if arm in GRAPH_TARGETS:
        cfg = json.loads(cmd[cmd.index('--compilation-config') + 1])
        if diagnostic or cfg['cudagraph_mode'] != 'PIECEWISE' or env.get('VLLM_USE_BREAKABLE_CUDAGRAPH') != '1':
            raise ValueError('DFly2 graph arms require clean breakable PIECEWISE')
        width = ARMS[arm] + 1
        if arm == 'dfly2-5a':
            env['DFLY2_PROPOSAL_BUDGET'] = '1'
            cmd.append('--no-async-scheduling')
        if arm in ('dfly2-3gm', 'dfly2-3gpm'):
            # Minimal-capture arms: replace, never union. The resolved config
            # derives prefill token graphs from this list and decode request
            # graphs {1,2} for query length 4, so C1/C2 keep dedicated graphs
            # while the stock 1/2/12/16-token captures are dropped.
            cfg['cudagraph_capture_sizes'] = [width, 2 * width]
        else:
            cfg['cudagraph_capture_sizes'] = sorted(set(cfg['cudagraph_capture_sizes']) | {width, 2 * width})
        replace('--compilation-config', json.dumps(cfg, separators=(',', ':')))
    if not graph:
        replace('--compilation-config', '{"cudagraph_mode":"NONE"}')
    replace('--speculative-config', json.dumps({'method': 'dspark', 'num_speculative_tokens': ARMS[arm]}, separators=(',', ':')))
    if arm == 'target0':
        index = cmd.index('--speculative-config')
        del cmd[index:index + 2]
    if graph:
        while '--enforce-eager' in cmd:
            cmd.remove('--enforce-eager')
    else:
        cmd.append('--enforce-eager')
    if cmd[cmd.index('--port') + 1] != '18321' or cmd[cmd.index('--host') + 1] != '127.0.0.1':
        raise ValueError('not the loopback lab endpoint')
    env['KP_A2A_KEY'] = '@RUN@'
    env['PYTHONNOUSERSITE'] = '1'
    # Keep generated caches and download homes separate from production.
    for key, suffix in {'HOME': 'home', 'TRITON_CACHE_DIR': 'triton', 'VLLM_CACHE_ROOT': 'vllm',
                        'XDG_CACHE_HOME': 'xdg', 'TORCH_EXTENSIONS_DIR': 'torch-ext', 'HF_HOME': 'hf',
                        'PYTHONPYCACHEPREFIX': 'pycache', 'MIOPEN_USER_DB_PATH': 'miopen-db',
                        'MIOPEN_CUSTOM_CACHE_DIR': 'miopen-cache'}.items():
        env[key] = f'@RUN@/{suffix}'
    # vLLM binds ZMQ IPC sockets under TMPDIR. The per-run results path can
    # exceed the 107-character sun_path limit, so keep sockets on a short /tmp
    # path; the placeholder stays stable in the preflight receipt.
    env['TMPDIR'] = '@SHORTTMP@'
    if env.get('PYTORCH_TUNABLEOP_ENABLED') != '0':
        raise ValueError('refusing writes to the production TunableOp database')
    for setting in ('DSV4_KP_IQ_LIB', 'DSV4_KP_ENGRAM_IQ4', 'DSV4_KP_GEMV_LIB', 'DSV4_KP_ROUTE_LIB',
                    'DSV4_KP_MHC_LIB', 'DSV4_SPLITK_LIBRARY'):
        if setting in env and not Path(env[setting]).is_file():
            raise ValueError(f'missing required artifact: {setting}')
    if arm.startswith('dfly2-') or diagnostic or arm in NATIVE_ATTN_ARMS:
        env.update(DFLY2_LAB='1' if arm.startswith('dfly2-') else '0',
                   DFLY2_WEIGHTS=str(WEIGHTS), DFLY2_ANGEL_CONFIG=str(ANGEL_CONFIG),
                   DFLY2_RUNNER_SOURCE=str(RUNNER), DFLY2_RUNNER_SHA256=PINS[RUNNER],
                   DFLY2_DIAGNOSTIC='1' if diagnostic else '0',
                   DFLY2_SERVE_DEBUG='1' if diagnostic else '0')
        if iterprof:
            # Opt-in full-iteration attribution (iteration_prof.py); the stock
            # phase timer already runs from the production environment. The
            # target span also works on stock-DSpark control arms, which is
            # what the matched d3/d5 verification-cost matrix needs; the
            # draft-side spans stay inert there. Arm validity was checked at
            # the top of arm_config.
            env['DFLY2_ITER_PROF'] = '1'
        env['PYTHONPATH'] = ':'.join((str(LAB / 'launch'), env['PYTHONPATH'], str(LAB), str(ANGEL)))
        if diagnostic:
            env['DFLY2_REPLAY_DIR'] = '@RUN@/replay'
            # Keep the leading overlapping causal rows so a four-row control
            # and a six-row reference can be compared boundary by boundary.
            env['DFLY2_TRACE_ROWS'] = '4'
            # Chunk RDNA2 sparse-MLA decode to the historical 4-row split
            # geometry so overlapping verification rows are width-invariant.
            env['DFLY2_ATTN_CHUNK'] = '1'
            if not arm.startswith('dfly2-'):
                env['DFLY2_CONTROL'] = '1'
            if arm == 'dspark3-match':
                plan = LAB/'launch/width_plan.json'
                env['DFLY2_FORCE_PROPOSALS'] = str(plan)
                env['DFLY2_FORCE_PROPOSALS_SHA256'] = digest(plan)
        if arm in ('dspark5n', 'dspark3n', 'dspark5g', 'dspark3g') and not diagnostic:
            # Clean stock-DSpark depth-5 benchmark with the exact native
            # sparse-MLA reduction; the drafter stays the production DSpark.
            env['DFLY2_CONTROL'] = '1'
        if arm in PRIVATE_TP or arm in NATIVE_ATTN_ARMS:
            # Preserve the verified width-four reduction geometry in both modes.
            env.pop('DFLY2_ATTN_CHUNK', None)
            env.update(DFLY2_ATTN_NATIVE='1', DFLY2_ATTN_NATIVE_LIB=str(KP_ATTN_LIB),
                       DFLY2_ATTN_NATIVE_SPLITS='0', DFLY2_ATTN_NATIVE_MIN='4')
            if arm in PRIVATE_TP:
                env['DFLY2_PRIVATE_TP'] = '1'
            if arm in GRAPH_TARGETS or arm in PRIVATE_TP or arm in ('dfly2-5s', 'dfly2-5t', 'dfly2-3s'):
                env['DFLY2_SLOT_CORRECTION'] = '1'
            if arm == 'dfly2-5t':
                env['DFLY2_TIME'] = '1'
            if arm == 'dfly2-5g-rm6':
                # Discriminator: keep the forced-18 native geometry and the
                # target graph, but stop kp_v41_attn_replay from replacing
                # >6-row attention segments. 6 is the replay wrapper's default
                # threshold; setting it explicitly records intent in the receipt.
                env['DSV4_KP_ATTN_REPLAY_MAXROWS'] = '6'
            if diagnostic:
                env['DFLY2_ATTN_NATIVE_LOG'] = '/tmp/dfly2-attn-native.log'
                env['DFLY2_ATTN_NATIVE_CHECK'] = '1'
    return env, cmd


def require_window():
    # window_tune.sh executes flock --no-fork, so this process must itself
    # own the lock and be in the lab transient service, never dsv4-c2.
    if not re.search(r'/v41-arm-[^/\n]+\.service$', Path('/proc/self/cgroup').read_text(), re.M):
        raise ValueError('not running in the guarded lab service')
    st = LOCK.stat()
    ident = (os.major(st.st_dev), os.minor(st.st_dev), st.st_ino)
    for line in Path('/proc/locks').read_text().splitlines():
        fields = line.split()
        if fields[1:5] == ['FLOCK', 'ADVISORY', 'WRITE', str(os.getpid())]:
            major, minor, inode = fields[5].split(':')
            if (int(major, 16), int(minor, 16), int(inode)) == ident:
                break
    else:
        raise ValueError('launcher does not own the performance lock')
    state = subprocess.check_output(['/usr/bin/systemctl', '--user', 'show', 'dsv4-c2.service',
                                     '-p', 'ActiveState', '--value'], text=True).strip()
    if state != 'inactive':
        raise ValueError(f'production is not inactive: {state}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=ARMS)
    parser.add_argument('--maxlen', type=int, default=34816, choices=(34816, 131072, 202752, 450560))
    parser.add_argument('--diagnostic', action='store_true')
    parser.add_argument('--iterprof', action='store_true',
                        help='enable DFLY2_ITER_PROF full-iteration attribution (dfly2 arms only)')
    parser.add_argument('--receipt', type=Path, help='save a new CPU preflight receipt under results/')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--run', metavar='PREFLIGHT_SHA256')
    mode.add_argument('--verify', metavar='PREFLIGHT_SHA256')
    args = parser.parse_args()
    if args.run:
        if args.receipt:
            parser.error('--receipt is CPU preflight only')
        require_window()
    if shutil.disk_usage(RESULTS).free < 8 * 2**30:
        raise ValueError('less than 8 GiB free on lab output filesystem')
    identity = checked_inputs()
    weights = {}
    for record in (DFLY / 'sha256.actual').read_text().splitlines():
        checksum, name = record.split()
        st = (WEIGHTS / name).stat()
        weights[name] = [checksum, st.st_size, st.st_mtime_ns]
    env, cmd = arm_config(args.arm, args.maxlen, args.diagnostic, iterprof=args.iterprof)
    libraries = {k: digest(Path(v)) for k, v in env.items() if v.endswith('.so') and Path(v).is_file()}
    model_artifacts = {}
    for path in sorted(TARGET.iterdir()):
        if path.is_file() and path.suffix in ('.json', '.safetensors'):
            stat = path.stat()
            model_artifacts[path.name] = [stat.st_size, stat.st_mtime_ns,
                                          digest(path) if path.suffix == '.json' else None]
    receipt = dict(**identity, weights=weights, target_artifacts=model_artifacts, libraries=libraries, env=env, argv=cmd)
    payload = json.dumps(receipt, sort_keys=True, indent=2).encode()
    stamp = hashlib.sha256(payload).hexdigest()
    if not args.run:
        if args.verify and args.verify != stamp:
            raise ValueError('preflight changed; refuse window')
        if args.receipt:
            if RESULTS.resolve() != RESULTS or args.receipt.parent.resolve() != RESULTS:
                raise ValueError('receipts must be saved directly under lab results/')
            with args.receipt.open('xb') as f:
                f.write(payload)
        print(payload.decode())
        print(f'PREFLIGHT_SHA256={stamp}', file=sys.stderr)
        return
    if args.run != stamp:
        raise ValueError('preflight changed; refuse launch')
    if RESULTS.resolve() != RESULTS:
        raise ValueError('lab results directory must not be redirected')
    import tempfile
    run = Path(tempfile.mkdtemp(prefix=f'phase2-{args.arm}-', dir=RESULTS))
    (run / 'preflight.json').write_bytes(payload)
    short_tmp = Path(tempfile.mkdtemp(prefix='dfly2-run-', dir='/tmp'))
    for key, value in tuple(env.items()):
        if value == '@SHORTTMP@':
            env[key] = str(short_tmp)
        elif value.startswith('@RUN@/'):
            path = run / value.removeprefix('@RUN@/')
            path.mkdir()
            env[key] = str(path)
    # Match window_tune's ownership-based shared-memory cleanup convention.
    env['KP_A2A_KEY'] = f'v41arm0-{os.getpid()}'
    os.chdir(run)
    print(f'DFLY2_PHASE2_RUN={run}', flush=True)
    os.execve(cmd[0], cmd, env)


if __name__ == '__main__':
    main()
