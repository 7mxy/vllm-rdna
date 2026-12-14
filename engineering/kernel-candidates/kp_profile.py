"""Kernel-perf profiler (measurement only, default OFF: DSV4_KP_PROFILE=1).

Adds CUDA-event + host-time spans around eager (non-captured) calls and around
every segment of a breakable-cudagraph replay. No arithmetic is touched; inside
a graph capture every wrapper is a pass-through.

Output: $ARM_OUT/kp-profile-pid<pid>.json, rewritten at each flush.
  labels[<step label>][<span name>] = {steps, calls, gpu_ms, host_ms}  (sums)
Step label = "R<tokens>x<n>" for each replayed graph in the step, or "E<rows>"
for an eager forward. GPU spans are stream-time between two events, so they
include GPU idle time while the host is late (compare with host_ms).
"""
import functools
import importlib.abc
import json
import os
import sys
import time

FLAG = 'DSV4_KP_PROFILE'
RUNNER = 'vllm.v1.worker.gpu.model_runner'
MODEL = 'vllm.models.deepseek_v4.amd.model'
ATTENTION = 'vllm.models.deepseek_v4.amd.rdna.attention'
EXPERTS = 'vllm.model_executor.layers.fused_moe.experts.rdna2_mxfp4_moe'
BREAKABLE = 'vllm.compilation.breakable_cudagraph'
PYNCCL = 'vllm.distributed.device_communicators.pynccl'
FLUSH_STEPS = int(os.environ.get('DSV4_KP_FLUSH_STEPS', '48'))
FLUSH_EVENTS = 40000

_s = dict(installed=False, calls=0, step=None, pending=[], events=0, agg={}, flushes=0, cap=None)


def enabled():
    return os.environ.get(FLAG) == '1'


def _capturing():
    cap = _s['cap']
    return cap is not None and cap.current() is not None


def _event():
    import torch
    ev = torch.cuda.Event(enable_timing=True)
    ev.record()
    return ev


def span(name_fn, fn):
    """Time fn when a step is open and no capture is active."""
    def timed(*args, **kwargs):
        step = _s['step']
        if step is None or _capturing():
            return fn(*args, **kwargs)
        e0 = _event()
        h0 = time.perf_counter()
        out = fn(*args, **kwargs)
        h1 = time.perf_counter()
        step['spans'].append((name_fn(args, kwargs) if callable(name_fn) else name_fn, e0, _event(), h1 - h0))
        return out
    timed._kp = True
    return timed


def _replay(self):
    step = _s['step']
    if step is None:
        for r in self.segments:
            r()
        return
    marks = [(None, _event(), time.perf_counter())]
    for i, r in enumerate(self.segments):
        r()
        func = getattr(r, 'func', None)
        kind = getattr(func, '__name__', None) or ('graph' if getattr(r, '__self__', None) is not None else 'eager')
        marks.append(('seg%03d:%s' % (i, kind), _event(), time.perf_counter()))
    step['replays'].append(marks)


def _begin():
    _s['step'] = dict(spans=[], replays=[], rows=0, tags=[], h0=time.perf_counter(), e0=_event())


def _end():
    step = _s['step']
    _s['step'] = None
    if step is None:
        return
    step['e1'] = _event()
    step['h1'] = time.perf_counter()
    _s['pending'].append(step)
    _s['events'] += 2 + 2 * len(step['spans']) + sum(len(m) for m in step['replays'])
    if len(_s['pending']) >= FLUSH_STEPS or _s['events'] >= FLUSH_EVENTS:
        flush()


def flush():
    pending, _s['pending'] = _s['pending'], []
    _s['events'] = 0
    if not pending:
        return
    pending[-1]['e1'].synchronize()
    agg = _s['agg']
    for step in pending:
        tags = ['R%s' % t for t in step['tags']] or ['E%d' % step['rows']]
        label = '+'.join(tags)
        cur = {}

        def add(name, gpu, host):
            c = cur.setdefault(name, [0, 0.0, 0.0])
            c[0] += 1
            c[1] += gpu
            c[2] += host * 1e3
        add('step', step['e0'].elapsed_time(step['e1']), step['h1'] - step['h0'])
        for name, e0, e1, host in step['spans']:
            add(name, e0.elapsed_time(e1), host)
        for marks in step['replays']:
            for (_, e0, h0), (name, e1, h1) in zip(marks, marks[1:]):
                add(name, e0.elapsed_time(e1), h1 - h0)
                add('replay.' + ('graph' if name.endswith(':graph') else 'eager'), e0.elapsed_time(e1), h1 - h0)
            add('replay.total', marks[0][1].elapsed_time(marks[-1][1]), marks[-1][2] - marks[0][2])
        dest = agg.setdefault(label, {})
        for name, (calls, gpu, host) in cur.items():
            d = dest.setdefault(name, dict(steps=0, calls=0, gpu_ms=0.0, host_ms=0.0))
            d['steps'] += 1
            d['calls'] += calls
            d['gpu_ms'] += gpu
            d['host_ms'] += host
    _s['flushes'] += 1
    try:
        path = os.path.join(os.environ['ARM_OUT'], 'kp-profile-pid%d.json' % os.getpid())
        with open(path + '.tmp', 'w') as stream:
            json.dump(dict(flushes=_s['flushes'], labels=agg), stream)
        os.replace(path + '.tmp', path)
    except Exception:
        pass


def _nccl_name(args, kwargs):
    t = args[1] if len(args) > 1 else kwargs.get('in_tensor')
    return 'nccl[%s,%d]' % (str(t.dtype).replace('torch.', ''), t.numel())


def _install_spans():
    if _s['installed']:
        return
    mods = {name: sys.modules.get(name) for name in (MODEL, ATTENTION, EXPERTS, BREAKABLE, PYNCCL)}
    if any(m is None for m in mods.values()):
        return
    _s['installed'] = True
    brk = mods[BREAKABLE]
    _s['cap'] = brk.BreakableCUDAGraphCapture
    brk.BreakableCUDAGraphCapture.replay = _replay
    original_wrapper_replay = brk.BreakableCUDAGraphWrapper._replay

    def wrapper_replay(self, entry, args, kwargs):
        step = _s['step']
        if step is not None:
            d = entry.batch_descriptor
            step['tags'].append('%sx%s' % (getattr(d, 'num_tokens', '?'), getattr(d, 'num_reqs', '?')))
        return original_wrapper_replay(self, entry, args, kwargs)
    brk.BreakableCUDAGraphWrapper._replay = wrapper_replay

    model = mods[MODEL]
    moe_forward = model.DeepseekV4MoE.forward

    def moe(self, hidden_states, *args, **kwargs):
        step = _s['step']
        if step is not None and not _capturing():
            step['rows'] = max(step['rows'], int(hidden_states.shape[0]))
        return moe_forward(self, hidden_states, *args, **kwargs)
    model.DeepseekV4MoE.forward = span('moe', moe)
    layer = model.DeepseekV4DecoderLayer
    for attr, name in (('_call_mhc_fused_post_pre', 'mhc_post_pre'), ('hc_pre', 'mhc_pre'), ('hc_post', 'mhc_post')):
        setattr(layer, attr, span(name, getattr(layer, attr)))
    attn_cls = mods[ATTENTION].DeepseekV4RDNAAttention
    attn_cls.forward = span('attn', attn_cls.forward)
    for attr in ('_o_proj', '_forward_decode_rdna', '_forward_prefill_rdna', '_forward_prefill', '_forward_decode',
                 '_run_parallel_input_projections', '_split_qkv_and_norm', '_prepare_and_attn', '_sparse_indexer_and_attn',
                 '_fused_qnorm_rope_kv_insert', '_fused_wqa_wkv_gemm', '_wq_b_proj', 'forward_mqa', '_wo_b_proj',
                 '_run_sequential_pipeline'):
        if hasattr(attn_cls, attr):
            setattr(attn_cls, attr, span('attn.' + attr.lstrip('_'), getattr(attn_cls, attr)))
    experts = mods[EXPERTS]
    for attr in ('moe_align_block_size', '_dynamic_fp8_quantize', '_swiglu_split'):
        if hasattr(experts, attr):
            setattr(experts, attr, span('moe.' + attr.lstrip('_'), getattr(experts, attr)))
    if hasattr(model, 'DeepseekV4MLP'):
        model.DeepseekV4MLP.forward = span('shared_mlp', model.DeepseekV4MLP.forward)
    experts._mxfp4_fp8_gemm_deterministic = span('moe.gemm_det', experts._mxfp4_fp8_gemm_deterministic)
    comm = mods[PYNCCL].PyNcclCommunicator
    comm.all_reduce = span(_nccl_name, comm.all_reduce)
    group = sys.modules.get('vllm.distributed.parallel_state')
    if group is not None:
        group.GroupCoordinator.all_reduce = span(
            lambda a, k: 'tp_reduce[%s,%d]' % (str(a[1].dtype).replace('torch.', ''), a[1].shape[0]),
            group.GroupCoordinator.all_reduce)


def install_census(brk):
    if os.environ.get('DSV4_KP_CENSUS') != '1' or getattr(brk.BreakableCUDAGraphWrapper._capture, '_kp_census', False):
        return
    # CPU-side operator census of one graph capture per batch descriptor (no GPU sync, no arithmetic).
    original_capture = brk.BreakableCUDAGraphWrapper._capture

    def capture_census(self, entry, args, kwargs):
        import torch
        try:
            prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True)
            prof.__enter__()
        except Exception:
            return original_capture(self, entry, args, kwargs)
        try:
            return original_capture(self, entry, args, kwargs)
        finally:
            try:
                prof.__exit__(None, None, None)
                d = entry.batch_descriptor
                rows = [dict(name=e.key, count=e.count, self_cpu_us=e.self_cpu_time_total,
                             shapes=str(getattr(e, 'input_shapes', ''))[:160])
                        for e in prof.key_averages(group_by_input_shape=True)]
                rows.sort(key=lambda r: -r['count'])
                path = os.path.join(os.environ['ARM_OUT'], 'kp-census-pid%d-t%s-r%s.json' % (
                    os.getpid(), getattr(d, 'num_tokens', 'x'), getattr(d, 'num_reqs', 'x')))
                with open(path, 'w') as stream:
                    json.dump(dict(segments=len(entry.capture.segments) if entry.capture else None, ops=rows), stream)
            except Exception:
                pass
    capture_census._kp_census = True
    brk.BreakableCUDAGraphWrapper._capture = capture_census


def install_module(module):
    cls = module.GPUModelRunner
    original = cls.execute_model
    if getattr(original, '_kp_profile', False):
        return

    @functools.wraps(original)
    def execute(self, *args, **kwargs):
        _s['calls'] += 1
        if _s['calls'] >= 3 and not _s['installed']:
            try:
                _install_spans()
            except Exception as exc:  # measurement must never break serving
                _s['installed'] = True
                try:
                    with open(os.path.join(os.environ['ARM_OUT'], 'kp-profile-error-pid%d.txt' % os.getpid()), 'w') as stream:
                        stream.write(repr(exc))
                except Exception:
                    pass
        dummy = kwargs.get('dummy_run', False)
        if not _s['installed'] or _s['cap'] is None or dummy:
            return original(self, *args, **kwargs)
        _begin()
        try:
            return original(self, *args, **kwargs)
        finally:
            try:
                _end()
            except Exception:
                _s['step'] = None

    execute._kp_profile = True
    cls.execute_model = execute


def install_import_hook():
    if not enabled():
        return
    previous = tuple(sys.meta_path)

    class Loader(importlib.abc.Loader):
        def __init__(self, original):
            self.original = original

        def create_module(self, spec):
            return self.original.create_module(spec)

        def exec_module(self, module):
            self.original.exec_module(module)
            if module.__name__ == BREAKABLE:
                install_census(module)
            else:
                install_module(module)

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname not in (RUNNER, BREAKABLE):
                return None
            for finder in previous:
                method = getattr(finder, 'find_spec', None)
                spec = method(fullname, path, target) if method else None
                if spec is not None:
                    spec.loader = Loader(spec.loader)
                    return spec
            return None

    sys.meta_path.insert(0, Finder())
    if RUNNER in sys.modules:
        install_module(sys.modules[RUNNER])
    if BREAKABLE in sys.modules:
        install_census(sys.modules[BREAKABLE])
