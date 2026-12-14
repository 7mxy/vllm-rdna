"""Opt-in full-iteration attribution for DFly2 arms (lab only, never production).

``DFLY2_ITER_PROF=1`` enables. ``DFLY2_ITER_PROF_EVERY=<n>`` (default 40) sets
the flush period in proposals; every TP rank prints one aggregate line per
flush, matching the ``[phase_timer.py]`` / ``[dfly2-time]`` convention.

What it adds on top of ``VLLM_RDNA_PHASE_TIMING`` (which already brackets the
whole iteration: prep / forward / pre_logits / lm_head / gather / logits /
sample / draft / gap):

* ``target`` — host and GPU span of the target verification execution inside
  ``GPUModelRunner.execute_model`` (the model call plus its immediate glue:
  kv-connector pre/post-forward and hidden-state extraction). This is the
  direct counterpart of the phase timer's ``forward`` segment, measured with
  this module's bounded-pending discipline instead of subtraction. Installed
  by ``install_target(runner_module)`` from the lab sitecustomize overlay
  after the runner module loads; skipped for dummy/profile runs and while a
  stream is capturing (host time only), mirroring ``phase_timer.op_begin``.
* ``propose`` — host and GPU span of ``EagerRunnerAdapter.propose`` (the whole
  draft phase minus prompt-logprob/output-copy/postprocess bookkeeping).
* ``assemble`` — host and GPU span of ``context.assemble_step`` (capture
  selection, FP8 latent gather, compact-layer construction).
* ``core`` — host and GPU span of ``DFly2Core.forward`` (the same region
  ``DFLY2_TIME`` splits into mtp/backbone/correction/head).
* ``ctx_rest`` — derived remainder: propose minus assemble minus core (cache
  group construction, bonus/idx extraction, replay bookkeeping, empty fill).

Spans are nested (assemble and core inside propose), so the printed values are
a breakdown of ``propose``, never additions to it. The phase timer's ``draft``
segment remains the authoritative outer boundary; ``propose`` should be slightly
smaller than ``draft`` because postprocess_sampled and the output-copy staging
run inside ``draft`` but outside ``propose``. ``target`` is NOT nested inside
``propose``: it brackets the verification execution of the same step, so
``target`` + ``propose`` + gap/prep/sample approximates the iteration total;
do not add ``ctx_rest`` to ``target``.

Measurement discipline:

* Every mark is an asynchronous CUDA event pair on the current stream plus a
  host ``perf_counter`` reading; nothing synchronises per proposal.
* Pending event pairs are held in a bounded list (at most one flush period's
  worth) and only waited on at flush time, same convention as
  ``phase_timer.flush``.
* Aggregates are running sums/counts; no per-step history is retained. The
  flush line carries a per-key count (``n=``) because ``target`` fires once
  per step while ``propose``/``assemble``/``core`` fire once per proposal.
* Installation is idempotent, fails closed if the expected symbols drifted, and
  every wrapper re-raises original exceptions unchanged.
* No numerics change: wrappers only record timings around unmodified calls.
* The target wrapper skips event recording while ``torch.cuda.is_current_stream_capturing()``
  (records host time only), so PIECEWISE capture/replay arms stay valid; the
  GPU mean then covers eager steps only and the count reflects all real steps.

Enable together with ``VLLM_RDNA_PHASE_TIMING=40`` for the outer iteration
breakdown, and optionally ``VLLM_RDNA_SYNC_DEBUG=40`` to deduplicate any host
synchronisation call sites inside the step. ``DFLY2_TIME`` may be combined but
synchronises per proposal, so it perturbs throughput; use one or the other for
clean benchmark runs.
"""

import os
import time

from contextlib import contextmanager
from collections import Counter

_KEYS = ('target', 'propose', 'assemble', 'core', 'draft_all', 'private_gather')
_routes = Counter()


def timed_gather(gather):
    def run(*args, **kwargs):
        if not _S['open']['draft_all']:
            return gather(*args, **kwargs)
        _begin('private_gather')
        try:
            return gather(*args, **kwargs)
        finally:
            _record('private_gather')
    return run


@contextmanager
def complete_draft():
    # Includes graph dispatch, projection and selection, regardless of internal
    # phase marks. Both speculators traverse this same runner call site.
    _begin('draft_all')
    try:
        yield
    finally:
        _record('draft_all')
        _S['calls'] += 1
        if _S['calls'] % _S['every'] == 0:
            _flush()

_S = {
    'installed': False,
    'target_installed': False,
    'every': 0,
    # name -> [gpu_ms_sum, host_ms_sum, count, gpu_count]
    'agg': {k: [0.0, 0.0, 0, 0] for k in _KEYS},
    # pending (name, ev_start, ev_end, host_ms) until the next flush;
    # ev_start is None for capture-skipped target spans (host time only)
    'pending': [],
    # open span starts per name (stack; single-threaded eager workers keep it at <=1)
    'open': {k: [] for k in _KEYS},
    'calls': 0,
}


def _enabled():
    return os.environ.get('DFLY2_ITER_PROF') == '1'


def _every():
    try:
        n = int(os.environ.get('DFLY2_ITER_PROF_EVERY', '40') or 40)
    except ValueError:
        n = 40
    return max(1, min(n, 10_000))


def _record(name):
    """Close the innermost open span of ``name``; queue its event pair.

    A span begun with ``events=False`` (capture-skipped target step) carries
    ``ev0 is None`` and contributes host time only.
    """
    import torch
    stack = _S['open'][name]
    if not stack:
        return
    ev0, t0 = stack.pop()
    host_ms = (time.perf_counter() - t0) * 1e3
    if ev0 is None:
        _S['pending'].append((name, None, None, host_ms))
        return
    ev1 = torch.cuda.Event(enable_timing=True)
    ev1.record()
    _S['pending'].append((name, ev0, ev1, host_ms))


def _begin(name, events=True):
    import torch
    if events:
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
    else:
        ev = None
    _S['open'][name].append((ev, time.perf_counter()))


def _end_propose():
    _record('propose')
    if _S['open']['draft_all']:
        return
    _S['calls'] += 1
    if _S['calls'] % _S['every'] == 0:
        _flush()


def _flush():
    """Wait on pending events once per period; print bounded aggregates."""
    done, _S['pending'] = _S['pending'], []
    for _, _, last, _ in reversed(done):
        if last is not None and hasattr(last, 'synchronize'):
            last.synchronize()
            break
    if _routes:
        import torch
        free, total = torch.cuda.mem_get_info()
        print('[dfly2-routes] (mode,real,padded):count', dict(_routes),
              'device_used_bytes=', total - free, flush=True)
    agg = _S['agg']
    for name, ev0, ev1, host_ms in done:
        if ev0 is not None:
            # elapsed_time blocks until ev1 completes: exactly one bounded wait
            # per flush period, never per proposal.
            agg[name][0] += ev0.elapsed_time(ev1)
            agg[name][3] += 1
        agg[name][1] += host_ms
        agg[name][2] += 1
    parts = []
    for key in _KEYS:
        gpu_sum, host_sum, n, gpu_n = agg[key]
        if n == 0:
            continue
        # Per-key count: target fires once per step, the draft spans once per
        # proposal. gpu_n counts GPU samples only; capture-skipped target steps
        # add host time without one, so target_gpu stays an eager-step mean.
        parts.append('%s_n=%d %s_gpu=%.2f(gpu_n=%d) %s_host=%.2f'
                     % (key, n, key, gpu_sum / max(gpu_n, 1), gpu_n,
                        key, host_sum / n))
    # Derived remainder of the propose span outside assemble+core.
    pn = agg['propose'][2]
    if pn:
        rest_gpu = agg['propose'][0] - agg['assemble'][0] - agg['core'][0]
        rest_host = agg['propose'][1] - agg['assemble'][1] - agg['core'][1]
        parts.append('ctx_rest_gpu=%.2f ctx_rest_host=%.2f' % (rest_gpu / pn, rest_host / pn))
    if parts:
        print('[dfly2-iterprof] calls=%d %s' % (_S['calls'], ' '.join(parts)), flush=True)


def install():
    """Idempotently wrap the three spans. Raises on symbol drift (fail closed)."""
    if _S['installed'] or not _enabled():
        return
    import runner_adapter
    import context as dfly2_context
    from draft_core import DFly2Core

    orig_propose = runner_adapter.EagerRunnerAdapter.propose
    orig_assemble = dfly2_context.assemble_step
    orig_forward = DFly2Core.forward
    if getattr(orig_propose, '_dfly2_iterprof', False):
        _S['installed'] = True
        return

    def propose(self, *args, **kwargs):
        _begin('propose')
        try:
            return orig_propose(self, *args, **kwargs)
        finally:
            _end_propose()

    def assemble(*args, **kwargs):
        _begin('assemble')
        try:
            return orig_assemble(*args, **kwargs)
        finally:
            _record('assemble')

    def forward(self, *args, **kwargs):
        _begin('core')
        try:
            return orig_forward(self, *args, **kwargs)
        finally:
            _record('core')

    propose._dfly2_iterprof = True
    assemble._dfly2_iterprof = True
    forward._dfly2_iterprof = True
    runner_adapter.EagerRunnerAdapter.propose = propose
    # runner_adapter imported assemble_step by value; patch both the module
    # global its call site resolves and the defining module.
    runner_adapter.assemble_step = assemble
    dfly2_context.assemble_step = assemble
    DFly2Core.forward = forward
    _S['every'] = _every()
    _S['installed'] = True


def install_target(runner_module=None):
    """Wrap ``GPUModelRunner.execute_model`` with the ``target`` span.

    Called from the lab sitecustomize overlay after the runner module loads
    (the module is not importable at site time). Same wrapper shape as the
    frozen ``kp_v41_iqcache`` hook: a plain function around ``execute_model``,
    which is outside torch.compile and CUDA-graph capture, so PIECEWISE arms
    stay valid. Dummy/profile runs are skipped; while a stream is capturing,
    only host time is recorded (``phase_timer.op_begin`` convention).

    Fails closed on symbol drift, like ``install()``.
    """
    if _S['target_installed'] or not _enabled():
        return
    if runner_module is None:
        import vllm.v1.worker.gpu.model_runner as runner_module
    cls = runner_module.GPUModelRunner
    orig = cls.execute_model
    if getattr(orig, '_dfly2_iterprof_target', False):
        _S['target_installed'] = True
        return

    def execute_model(self, scheduler_output, *args, **kwargs):
        import torch
        # Signature order after scheduler_output: intermediate_tensors,
        # dummy_run, skip_attn_for_dummy_run, is_profile, ...
        dummy = bool(kwargs.get('dummy_run', False)) or (
            len(args) >= 2 and bool(args[1]))
        profile = bool(kwargs.get('is_profile', False)) or (
            len(args) >= 4 and bool(args[3]))
        if dummy or profile:
            return orig(self, scheduler_output, *args, **kwargs)
        capturing = False
        try:
            capturing = torch.cuda.is_current_stream_capturing()
        except Exception:
            pass
        _begin('target', events=not capturing)
        manager = getattr(self, 'cudagraph_manager', None)
        wrapper = getattr(manager, 'breakable_cg_runner', None)
        replayed = False
        if wrapper is not None:
            replay = wrapper._replay
            def counted(*a, **kw):
                nonlocal replayed
                out = replay(*a, **kw)
                replayed = True
                return out
            wrapper._replay = counted
        try:
            result = orig(self, scheduler_output, *args, **kwargs)
            state = getattr(self, 'execute_model_state', None)
            if state is not None:
                b = state.input_batch
                _routes['replay' if replayed else 'nonreplay', b.num_tokens, b.num_tokens_after_padding] += 1
            return result
        finally:
            if wrapper is not None:
                wrapper._replay = replay
            _record('target')

    execute_model._dfly2_iterprof_target = True
    cls.execute_model = execute_model
    _S['every'] = _every()
    _S['target_installed'] = True
