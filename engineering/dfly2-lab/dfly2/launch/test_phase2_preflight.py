"""CPU-only checks for the exact host launcher; never invoke the window harness."""

import json
import os
from pathlib import Path
import subprocess
import unittest

import phase2


class Phase2PreflightTests(unittest.TestCase):
    def test_forced_width_is_explicit_pinned_and_not_a_benchmark_arm(self):
        env, cmd = phase2.arm_config('dspark3-match',34816,True)
        self.assertEqual(env['DFLY2_FORCE_PROPOSALS_SHA256'],phase2.digest(Path(env['DFLY2_FORCE_PROPOSALS'])))
        self.assertEqual(env['DFLY2_LAB'],'0')
        self.assertEqual(env['DFLY2_CONTROL'],'1')
        plain, _ = phase2.arm_config('dspark3',34816,True)
        self.assertNotIn('DFLY2_FORCE_PROPOSALS',plain)
        with self.assertRaisesRegex(ValueError,'diagnostic-only'):
            phase2.arm_config('dspark3-match',34816,False)

    def test_diagnostic_controls_do_not_replace_or_load_dfly(self):
        for arm in ('target0', 'dspark3', 'dspark4', 'dspark5'):
            env, cmd = phase2.arm_config(arm, 34816, True)
            self.assertEqual(env['DFLY2_LAB'], '0')
            self.assertEqual(env['DFLY2_CONTROL'], '1')
            self.assertEqual(env['DFLY2_REPLAY_DIR'], '@RUN@/replay')
            if arm == 'target0':
                self.assertNotIn('--speculative-config', cmd)
            else:
                spec = json.loads(cmd[cmd.index('--speculative-config') + 1])
                self.assertEqual(spec['num_speculative_tokens'], phase2.ARMS[arm])

    def test_private_tp_is_opt_in(self):
        for arm in ('dfly2-5p', 'dfly2-3p', 'dfly2-5s'):
            env, cmd = phase2.arm_config(arm, 34816, False)
            self.assertEqual(env.get('DFLY2_PRIVATE_TP'), '1' if arm.endswith('p') else None)
            self.assertEqual(env['DFLY2_SLOT_CORRECTION'], '1')
            self.assertEqual(env['DFLY2_ATTN_NATIVE'], '1')
            self.assertNotIn('DFLY2_TIME', env)

    def test_combined_graph_private_tp_and_replay_discriminator(self):
        for arm, depth in (('dfly2-3gp', 3), ('dfly2-5gp', 5)):
            env, cmd = phase2.arm_config(arm, 34816, False)
            self.assertEqual(env['DFLY2_LAB'], '1')
            self.assertEqual(env['DFLY2_PRIVATE_TP'], '1')
            self.assertEqual(env['DFLY2_SLOT_CORRECTION'], '1')
            self.assertEqual(env['DFLY2_ATTN_NATIVE'], '1')
            self.assertNotIn('--enforce-eager', cmd)
            cfg = json.loads(cmd[cmd.index('--compilation-config') + 1])
            self.assertEqual(cfg['cudagraph_mode'], 'PIECEWISE')
            width = depth + 1
            self.assertIn(width, cfg['cudagraph_capture_sizes'])
            self.assertIn(2 * width, cfg['cudagraph_capture_sizes'])
            spec = json.loads(cmd[cmd.index('--speculative-config') + 1])
            self.assertEqual(spec['num_speculative_tokens'], depth)
        env, cmd = phase2.arm_config('dfly2-5g-rm6', 34816, False)
        self.assertEqual(env['DSV4_KP_ATTN_REPLAY_MAXROWS'], '6')
        self.assertNotIn('DFLY2_PRIVATE_TP', env)
        self.assertNotIn('--enforce-eager', cmd)

    def test_minimal_capture_graph_arms(self):
        # -gm/-gpm replace the stock capture list with exactly the emitted d3
        # widths; every other graph arm keeps the stock union.
        for arm, private_tp in (('dfly2-3gm', False), ('dfly2-3gpm', True)):
            env, cmd = phase2.arm_config(arm, 34816, False)
            self.assertEqual(env['DFLY2_LAB'], '1')
            self.assertEqual(env.get('DFLY2_PRIVATE_TP'), '1' if private_tp else None)
            self.assertEqual(env['DFLY2_SLOT_CORRECTION'], '1')
            self.assertEqual(env['DFLY2_ATTN_NATIVE'], '1')
            self.assertNotIn('--enforce-eager', cmd)
            cfg = json.loads(cmd[cmd.index('--compilation-config') + 1])
            self.assertEqual(cfg['cudagraph_mode'], 'PIECEWISE')
            self.assertEqual(cfg['cudagraph_capture_sizes'], [4, 8])
            spec = json.loads(cmd[cmd.index('--speculative-config') + 1])
            self.assertEqual(spec['num_speculative_tokens'], 3)
        env, cmd = phase2.arm_config('dfly2-3g', 34816, False)
        cfg = json.loads(cmd[cmd.index('--compilation-config') + 1])
        self.assertEqual(cfg['cudagraph_capture_sizes'], [1, 2, 4, 8, 12, 16])

    def test_matched_arms_and_no_inherited_knobs(self):
        control, cmd = phase2.arm_config('dspark3', 34816, False)
        self.assertFalse(any(k.startswith('DFLY2_') for k in control))
        for arm in ('dfly2-3', 'dfly2-4', 'dfly2-5'):
            env, candidate = phase2.arm_config(arm, 34816, False)
            spec_at = cmd.index('--speculative-config') + 1
            self.assertEqual(candidate[:spec_at] + candidate[spec_at + 1:], cmd[:spec_at] + cmd[spec_at + 1:])
            self.assertEqual(json.loads(candidate[spec_at])['num_speculative_tokens'], phase2.ARMS[arm])
            self.assertEqual({k: v for k, v in env.items() if k != 'PYTHONPATH' and not k.startswith('DFLY2_')},
                             {k: v for k, v in control.items() if k != 'PYTHONPATH'})
            self.assertEqual(env['DSV4_KP_IQ_HOT_PER_LAYER'], '51')
            self.assertEqual(env['TMPDIR'], '@SHORTTMP@')
            self.assertEqual(env['HOME'], '@RUN@/home')
            self.assertEqual(candidate[candidate.index('--port') + 1], '18321')

    def test_actual_startup_hook_compiles_runner_and_rejects_drift(self):
        env, cmd = phase2.arm_config('dfly2-5', 34816, True)
        env.update(HIP_VISIBLE_DEVICES='', CUDA_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='')
        script = '''
import sys
import sitecustomize
from types import CodeType
from pathlib import Path
p = Path(sys.argv[1])
finder = next(f for f in sys.meta_path if isinstance(f, sitecustomize.OverlayFinder))
spec = finder.find_spec(sitecustomize.RUNNER_NAME, [str(p.parent)])
code = spec.loader.get_code(sitecustomize.RUNNER_NAME)
def names(c):
    return set(c.co_names).union(*(names(k) for k in c.co_consts if isinstance(k, CodeType)))
assert 'DFly2Speculator' in names(code)
assert sitecustomize.RUNNER_NAME not in sys.modules
assert '/dev/kfd' not in Path('/proc/self/maps').read_text()
'''
        check = [cmd[0], '-Bc', script, str(phase2.RUNNER)]
        subprocess.run(check, env=env, check=True)
        wrong = subprocess.run(check, env=dict(env, DFLY2_RUNNER_SHA256='0' * 64), capture_output=True)
        self.assertNotEqual(wrong.returncode, 0)
        self.assertIn(b'DFly2 runtime runner hash changed', wrong.stderr)

    def test_direct_serve_is_refused(self):
        proc = subprocess.run(['/bin/bash', str(phase2.LAB / 'launch/serve_phase2.sh')],
                              env=dict(os.environ, DFLY2_PHASE2_ARM='dfly2-5', DFLY2_PHASE2_PREFLIGHT='0'*64),
                              capture_output=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn(b'not running in the guarded lab service', proc.stderr)

    def test_inference_only_checkpoint_import_in_serving_venv(self):
        env, cmd = phase2.arm_config('dfly2-5', 34816, True)
        env.update(HIP_VISIBLE_DEVICES='', CUDA_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='',
                   OMP_NUM_THREADS='1')
        script = '''
import os, sys, torch
from pathlib import Path
def no_gpu():
    raise AssertionError('CPU smoke attempted GPU initialization')
torch.cuda.is_available = lambda: False
torch.cuda.device_count = lambda: 0
torch.cuda._lazy_init = no_gpu
from checkpoint import checkpoint_config, make_meta_model
config = checkpoint_config(os.environ['DFLY2_WEIGHTS'], os.environ['DFLY2_ANGEL_CONFIG'])
model = make_meta_model(config)
assert len(model.layers) == 3
assert 'angelspec.models.ops.loss_mask' not in sys.modules
assert 'numba' not in sys.modules
assert '/dev/kfd' not in Path('/proc/self/maps').read_text()
'''
        subprocess.run([cmd[0], '-Bc', script], env=env, check=True)

    def test_native_attention_arm_and_uninstrumented_benchmark(self):
        env, cmd = phase2.arm_config('dfly2-5n', 34816, True)
        self.assertEqual(env['DFLY2_LAB'], '1')
        self.assertEqual(env['DFLY2_ATTN_NATIVE'], '1')
        self.assertEqual(env['DFLY2_ATTN_NATIVE_SPLITS'], '0')  # 0 = auto default_splits(4,H)
        self.assertEqual(env['DFLY2_ATTN_NATIVE_MIN'], '4')
        self.assertNotIn('DFLY2_ATTN_CHUNK', env)
        self.assertTrue(env['DFLY2_ATTN_NATIVE_LIB'].endswith('.so'))
        self.assertTrue(Path(env['DFLY2_ATTN_NATIVE_LIB']).is_file())
        spec = json.loads(cmd[cmd.index('--speculative-config') + 1])
        self.assertEqual(spec['num_speculative_tokens'], 5)
        bench, bench_cmd = phase2.arm_config('dfly2-5n', 34816, False)
        self.assertEqual(bench_cmd, cmd)
        for key in ('DFLY2_ATTN_NATIVE', 'DFLY2_ATTN_NATIVE_LIB',
                    'DFLY2_ATTN_NATIVE_SPLITS', 'DFLY2_ATTN_NATIVE_MIN'):
            self.assertEqual(bench[key], env[key])
        self.assertEqual(bench['DFLY2_SERVE_DEBUG'], '0')
        self.assertNotIn('DFLY2_ATTN_NATIVE_CHECK', bench)
        self.assertNotIn('DFLY2_REPLAY_DIR', bench)

    def test_native_attention_overlay_passthrough_and_guard(self):
        import rdna2_attn_native as native

        calls = []

        class FakeModule:
            @staticmethod
            def _hip_sparse_attn_decode(*args):
                calls.append(len(args[0]))
                return 'orig'

        module = FakeModule()
        old = (native._MIN, native._SPLITS, native._LIB)
        try:
            native._MIN, native._SPLITS = 4, 4
            native._LIB = str(phase2.KP_ATTN_LIB)
            self.assertTrue(native.install(module))
            # Re-install is a no-op (already marked).
            self.assertFalse(native.install(module))
            q = __import__('torch').zeros(3, 1)  # B=3 <= MIN -> passthrough
            self.assertEqual(module._hip_sparse_attn_decode(q, None, None, True, None, None, None, None, None, 0.0, None), 'orig')
            self.assertEqual(calls, [3])
        finally:
            native._MIN, native._SPLITS, native._LIB = old

    def test_kp_attn_lib_exposes_fixed_split_op(self):
        lib = phase2.KP_ATTN_LIB
        if not lib.is_file() or lib.stat().st_size == 0:
            self.skipTest('kp_attn candidate library not built (source publication fixture)')
        import torch
        if not hasattr(torch.ops.kp_attn, 'decode'):
            torch.ops.load_library(str(lib))
        self.assertTrue(hasattr(torch.ops.kp_attn, 'decode'))
        # The live decode runs H=16 (64 heads / TP4). The proven chunked path
        # always calls the kernel with B<=4, i.e. default_splits(4,16)=18; the
        # native arm reproduces that dynamically. H=64 rows are shown only to
        # document the width dependence of the production formula.
        self.assertEqual(torch.ops.kp_attn.default_splits(4, 16), 18)
        self.assertEqual(torch.ops.kp_attn.default_splits(6, 16), 12)
        self.assertEqual(torch.ops.kp_attn.default_splits(8, 16), 9)
        self.assertEqual(torch.ops.kp_attn.default_splits(4, 64), 4)


    def test_overlay_loader_applies_frozen_runner_hook_once(self):
        import importlib.util
        import types
        path = phase2.LAB / 'launch/sitecustomize.py'
        spec = importlib.util.spec_from_file_location('lab_sitecustomize_chain_test', path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        calls = []
        mod._FROZEN_RUNNER_HOOK = lambda module: calls.append(module)

        class Loader(mod.OverlayLoader):
            def get_code(self, fullname):
                return compile('VALUE = 7', self.path, 'exec')

        loader = Loader('fake_runner_module', '/tmp/fake_runner_module.py')
        module = types.ModuleType('fake_runner_module')
        loader.exec_module(module)
        self.assertEqual(module.VALUE, 7)
        self.assertEqual(calls, [module])


    def test_iterprof_is_opt_in_and_scoped(self):
        for arm in ('dfly2-5s', 'dfly2-5t', 'dfly2-5p', 'dfly2-3p',
                    'dfly2-3n', 'dfly2-3s'):
            env, cmd = phase2.arm_config(arm, 34816, False, iterprof=True)
            self.assertEqual(env['DFLY2_ITER_PROF'], '1')
            plain, _ = phase2.arm_config(arm, 34816, False)
            self.assertNotIn('DFLY2_ITER_PROF', plain)
        # Stock-DSpark native control arms may carry the target span for the
        # matched verification-cost matrix; draft-side spans stay inert there.
        for arm in ('dspark3n', 'dspark5n', 'dspark3g', 'dspark5g'):
            env, _ = phase2.arm_config(arm, 34816, False, iterprof=True)
            self.assertEqual(env['DFLY2_ITER_PROF'], '1')
        for arm in ('target0', 'dspark3', 'dspark4', 'dspark5'):
            with self.assertRaisesRegex(ValueError, 'iterprof is only valid'):
                phase2.arm_config(arm, 34816, False, iterprof=True)

    def test_matrix_depth3_arms_are_native_eager(self):
        for arm in ('dfly2-3n', 'dfly2-3s'):
            env, cmd = phase2.arm_config(arm, 34816, False)
            import json as _json
            spec = _json.loads(cmd[cmd.index('--speculative-config') + 1])
            self.assertEqual(spec['num_speculative_tokens'], 3)
            self.assertEqual(env['DFLY2_LAB'], '1')
            self.assertEqual(env['DFLY2_ATTN_NATIVE'], '1')
            self.assertIn('--enforce-eager', cmd)
            self.assertNotIn('DFLY2_PRIVATE_TP', env)
        # Slot correction only on the -s variant, matching dfly2-5s/5t.
        self.assertEqual(self._correction('dfly2-3n'), '0')
        self.assertEqual(self._correction('dfly2-3s'), '1')
        self.assertEqual(self._correction('dfly2-3'), '0')

    def _correction(self, arm):
        env, _ = phase2.arm_config(arm, 34816, False)
        return env.get('DFLY2_SLOT_CORRECTION', '0')

    def test_iteration_prof_wrapper_installs_on_lab_modules(self):
        # CPU-only: the wrappers must attach to the real lab call sites when
        # DFLY2_ITER_PROF=1, and stay inert otherwise.
        import importlib
        import subprocess
        import sys
        code = (
            'import os, sys;'
            'sys.path.insert(0, %r);'
            'import iteration_prof;'
            'iteration_prof.install();'
            'import runner_adapter, draft_core;'
            'print(getattr(runner_adapter.EagerRunnerAdapter.propose, "_dfly2_iterprof", False),'
            'getattr(runner_adapter.assemble_step, "_dfly2_iterprof", False),'
            'getattr(draft_core.DFly2Core.forward, "_dfly2_iterprof", False))'
            % str(phase2.LAB)
        )
        env = dict(os.environ, DFLY2_ITER_PROF='1', PYTHONPATH=str(phase2.LAB))
        out = subprocess.run([sys.executable, '-B', '-c', code], env=env,
                             capture_output=True, text=True, timeout=120)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip().splitlines()[-1], 'True True True')


if __name__ == '__main__':
    unittest.main()
