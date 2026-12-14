"""CPU-only regression for iteration_prof (no GPU required).

Stubs torch.cuda.Event so the wrapper bookkeeping, bounded pending list, flush
aggregation and fail-closed install behaviour are exercised on CPU.
"""

import io
import os
import sys
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path

LAB = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB))

import torch  # noqa: E402


class FakeEvent:
    """Monotonic fake stream clock: each record() advances a shared counter."""

    _clock = [0.0]

    def __init__(self, enable_timing=False):
        self.t = None

    def record(self, stream=None):
        FakeEvent._clock[0] += 1.0
        self.t = FakeEvent._clock[0]

    def elapsed_time(self, other):
        assert other.t is not None and self.t is not None
        return abs(self.t - other.t)

    def synchronize(self):
        pass


def _install_fake_cuda():
    FakeEvent._clock = [0.0]
    FakeEvent._capturing = [False]
    torch.cuda.Event = FakeEvent
    torch.cuda.synchronize = lambda *a, **k: None
    torch.cuda.is_current_stream_capturing = lambda: FakeEvent._capturing[0]


def _fake_runner_module():
    """Minimal stand-in for vllm.v1.worker.gpu.model_runner."""
    mod = types.ModuleType('fake_runner')

    class GPUModelRunner:
        def execute_model(self, scheduler_output, intermediate_tensors=None,
                          dummy_run=False, skip_attn_for_dummy_run=False,
                          is_profile=False, *args, **kwargs):
            exc = getattr(GPUModelRunner, 'FAIL_WITH', None)
            if exc is not None:
                raise exc
            return ('out', scheduler_output, dummy_run, is_profile)

    mod.GPUModelRunner = GPUModelRunner
    return mod


class IterationProfTest(unittest.TestCase):
    def setUp(self):
        _install_fake_cuda()
        # Fresh lab modules per test so wrappers never leak between tests.
        for name in list(sys.modules):
            if name in ('iteration_prof', 'runner_adapter', 'context',
                        'draft_core', 'capture', 'reuse_cache', 'reuse_inputs',
                        'live_replay'):
                del sys.modules[name]
        os.environ['DFLY2_ITER_PROF'] = '1'
        os.environ['DFLY2_ITER_PROF_EVERY'] = '2'

        # Minimal stand-ins with the exact call shapes iteration_prof patches.
        ra = types.ModuleType('runner_adapter')
        ctx = types.ModuleType('context')

        def assemble_step(*args, **kwargs):
            return 'ctx'

        ctx.assemble_step = assemble_step
        # Mirror the real `from context import assemble_step` binding: the
        # call site resolves the module global at call time.
        ra.assemble_step = assemble_step

        class EagerRunnerAdapter:
            def propose(self, *args, **kwargs):
                ra.assemble_step(*args)
                from draft_core import DFly2Core
                DFly2Core().forward(*args[1:])
                return 'ok'

        ra.EagerRunnerAdapter = EagerRunnerAdapter
        sys.modules['runner_adapter'] = ra
        sys.modules['context'] = ctx

        dc = types.ModuleType('draft_core')

        class DFly2Core:
            def forward(self, *args, **kwargs):
                exc = getattr(dc, 'FAIL_WITH', None)
                if exc is not None:
                    raise exc
                return 'core'

        dc.DFly2Core = DFly2Core
        sys.modules['draft_core'] = dc

        import iteration_prof
        self.ip = iteration_prof

    def tearDown(self):
        for var in ('DFLY2_ITER_PROF', 'DFLY2_ITER_PROF_EVERY'):
            os.environ.pop(var, None)

    def test_install_is_idempotent_and_wraps_call_sites(self):
        self.ip.install()
        self.ip.install()  # idempotent
        adapter = sys.modules['runner_adapter'].EagerRunnerAdapter()
        out = io.StringIO()
        with redirect_stdout(out):
            result = adapter.propose('a', 'b')
        self.assertEqual(result, 'ok')
        self.assertTrue(getattr(
            sys.modules['runner_adapter'].EagerRunnerAdapter.propose,
            '_dfly2_iterprof', False))
        # Nothing flushed yet (period 2, calls 1).
        self.assertEqual(out.getvalue(), '')

    def test_flush_aggregates_and_bounds_pending(self):
        self.ip.install()
        adapter = sys.modules['runner_adapter'].EagerRunnerAdapter()
        out = io.StringIO()
        with redirect_stdout(out):
            for _ in range(4):  # period 2 -> two flushes
                adapter.propose('a', 'b')
        lines = [l for l in out.getvalue().splitlines() if l]
        self.assertEqual(len(lines), 2)
        self.assertIn('calls=2', lines[0])
        self.assertIn('calls=4', lines[1])
        for line in lines:
            for key in ('propose_gpu=', 'propose_host=', 'assemble_gpu=',
                        'core_gpu=', 'ctx_rest_gpu='):
                self.assertIn(key, line)
        # Bounded collection: pending drained at every flush.
        self.assertEqual(self.ip._S['pending'], [])
        self.assertEqual(self.ip._S['calls'], 4)
        agg = self.ip._S['agg']
        self.assertEqual(agg['propose'][2], 4)
        self.assertEqual(agg['assemble'][2], 4)
        self.assertEqual(agg['core'][2], 4)
        # Fake clock: propose span encloses assemble+core; GPU sums are exact.
        self.assertGreaterEqual(agg['propose'][0],
                                agg['assemble'][0] + agg['core'][0])

    def test_exception_propagates_and_state_recovers(self):
        self.ip.install()
        dc = sys.modules['draft_core']

        class Boom(Exception):
            pass

        # The stubbed inner forward raises through iteration_prof's wrapper;
        # the propose and assemble wrappers must still close their spans via
        # their finally clauses before the exception propagates.
        dc.FAIL_WITH = Boom('y')
        adapter = sys.modules['runner_adapter'].EagerRunnerAdapter()
        with self.assertRaises(Boom):
            adapter.propose('a', 'b')
        self.assertEqual(self.ip._S['open']['propose'], [])
        self.assertEqual(self.ip._S['open']['assemble'], [])
        self.assertEqual(self.ip._S['open']['core'], [])
        # The failed proposal is still queued for the next flush (bounded).
        self.assertEqual(len(self.ip._S['pending']), 3)

    def test_disabled_by_default(self):
        os.environ.pop('DFLY2_ITER_PROF')
        import importlib
        ip = importlib.import_module('iteration_prof')
        importlib.reload(ip)
        ip.install()
        self.assertFalse(ip._S['installed'])

    # --- target verification span (install_target) -------------------------

    def test_install_target_wraps_and_skips_dummy_and_profile(self):
        runner = _fake_runner_module()
        self.ip.install_target(runner)
        self.ip.install_target(runner)  # idempotent
        self.assertTrue(self.ip._S['target_installed'])
        self.assertTrue(getattr(
            runner.GPUModelRunner.execute_model, '_dfly2_iterprof_target', False))
        inst = runner.GPUModelRunner()
        out = io.StringIO()
        with redirect_stdout(out):
            # Real step: span recorded. Period 2 -> no flush yet (call 1 of
            # target does not drive flushing; only propose calls do).
            self.assertEqual(inst.execute_model('so')[0], 'out')
            # Dummy run: passed through untouched, no span.
            self.assertEqual(
                inst.execute_model('so', dummy_run=True),
                ('out', 'so', True, False))
            # Profile run: same.
            self.assertEqual(
                inst.execute_model('so', is_profile=True),
                ('out', 'so', False, True))
        self.assertEqual(out.getvalue(), '')
        # One real span pending; dummy/profile added none.
        self.assertEqual(len(self.ip._S['pending']), 1)
        self.assertEqual(self.ip._S['pending'][0][0], 'target')

    def test_target_span_flushes_with_per_key_counts(self):
        runner = _fake_runner_module()
        self.ip.install_target(runner)
        # Also install the draft-side spans so one flush line shows both.
        self.ip.install()
        inst = runner.GPUModelRunner()
        adapter = sys.modules['runner_adapter'].EagerRunnerAdapter()
        out = io.StringIO()
        with redirect_stdout(out):
            for _ in range(4):  # period 2 -> two propose-driven flushes
                inst.execute_model('so')
                adapter.propose('a', 'b')
        lines = [l for l in out.getvalue().splitlines() if l]
        self.assertEqual(len(lines), 2)
        for line in lines:
            self.assertIn('target_gpu=', line)
            self.assertIn('propose_n=', line)
        # Cumulative aggregates at the final flush: 4 steps, 4 proposals.
        self.assertIn('target_n=4', lines[-1])
        self.assertIn('propose_n=4', lines[-1])
        self.assertIn('(gpu_n=4)', lines[-1])
        self.assertEqual(self.ip._S['agg']['target'][2], 4)
        self.assertEqual(self.ip._S['agg']['target'][3], 4)

    def test_target_capture_skip_records_host_time_only(self):
        os.environ['DFLY2_ITER_PROF_EVERY'] = '1'
        runner = _fake_runner_module()
        self.ip.install_target(runner)
        FakeEvent._capturing[0] = True
        inst = runner.GPUModelRunner()
        out = io.StringIO()
        with redirect_stdout(out):
            inst.execute_model('so')
            # Force a flush through the propose-driven trigger (period 1).
            self.ip.install()
            adapter = sys.modules['runner_adapter'].EagerRunnerAdapter()
            adapter.propose('a', 'b')
        lines = [l for l in out.getvalue().splitlines() if l]
        self.assertTrue(lines)
        agg = self.ip._S['agg']
        # The captured step contributed host time but no GPU sample.
        self.assertEqual(agg['target'][2], 1)
        self.assertEqual(agg['target'][3], 0)
        self.assertIn('target_gpu=0.00(gpu_n=0)', lines[0])

    def test_target_exception_propagates_and_span_closes(self):
        runner = _fake_runner_module()
        self.ip.install_target(runner)

        class Boom(Exception):
            pass

        runner.GPUModelRunner.FAIL_WITH = Boom('y')
        inst = runner.GPUModelRunner()
        with self.assertRaises(Boom):
            inst.execute_model('so')
        self.assertEqual(self.ip._S['open']['target'], [])
        # The failed step is still queued for the next flush (bounded).
        self.assertEqual(len(self.ip._S['pending']), 1)

    def test_install_target_disabled_by_default(self):
        os.environ.pop('DFLY2_ITER_PROF')
        import importlib
        ip = importlib.import_module('iteration_prof')
        importlib.reload(ip)
        runner = _fake_runner_module()
        ip.install_target(runner)
        self.assertFalse(ip._S['target_installed'])
        self.assertFalse(hasattr(
            runner.GPUModelRunner.execute_model, '_dfly2_iterprof_target'))


if __name__ == '__main__':
    unittest.main()