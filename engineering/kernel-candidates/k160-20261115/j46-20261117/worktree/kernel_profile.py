"""Opt-in diagnostic host/device spans; no math, tensor or KV mutations.

Event spans include stream idle/host dispatch time, are not exclusive kernel
times, and nested categories must not be added together. No per-op synchronize.
"""
import functools
import json
import os
from pathlib import Path
import time

_cycle = None
_sequence = 0
_stage = 'target'


def trigger():
    directory = os.environ.get('DSV4_KERNEL_PROFILE_DIR')
    if not directory or _sequence >= 96:
        return None
    path = Path(directory) / 'enabled'
    if not path.exists():
        return None
    return directory


def span(original, name, stage=None):
    @functools.wraps(original)
    def wrapped(*args, **kwargs):
        global _stage
        import torch
        if torch.compiler.is_compiling():
            return original(*args, **kwargs)
        if _cycle is None:
            return original(*args, **kwargs)
        if torch.cuda.is_current_stream_capturing():
            return original(*args, **kwargs)
        old_stage = _stage
        if stage is not None:
            _stage = stage
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        started = time.perf_counter_ns()
        try:
            return original(*args, **kwargs)
        finally:
            end.record()
            _cycle['spans'].append((_stage + ':' + name, begin, end,
                                    (time.perf_counter_ns() - started) / 1e6))
            _stage = old_stage
    return wrapped


def execute_wrapper(original):
    timed = span(original, 'execute')

    @functools.wraps(original)
    def wrapped(self, scheduler_output, *args, **kwargs):
        global _cycle, _sequence
        directory = trigger()
        # Dummy/capture/profiling calls must remain untouched.
        if not directory or kwargs.get('dummy_run') or (len(args) > 1 and args[1]):
            return original(self, scheduler_output, *args, **kwargs)
        if not scheduler_output.num_scheduled_tokens or max(scheduler_output.num_scheduled_tokens.values()) > 16:
            return original(self, scheduler_output, *args, **kwargs)
        workload = json.loads((Path(directory) / 'enabled').read_text())
        if len(scheduler_output.num_scheduled_tokens) < workload.get('min_active_reqs', 1):
            return original(self, scheduler_output, *args, **kwargs)
        import torch
        if torch.cuda.is_current_stream_capturing():
            return original(self, scheduler_output, *args, **kwargs)
        if _cycle is not None:
            raise RuntimeError('Unfinished diagnostic cycle')
        _sequence += 1
        _cycle = dict(sequence=_sequence, directory=directory, spans=[],
                      started_ns=time.monotonic_ns(),
                      workload=workload,
                      scheduled=dict(scheduler_output.num_scheduled_tokens),
                      scheduled_drafts={k: len(v) for k, v in scheduler_output.scheduled_spec_decode_tokens.items()})
        try:
            result = timed(self, scheduler_output, *args, **kwargs)
        except BaseException:
            _cycle = None
            raise
        state = self.execute_model_state
        if state is None:
            _cycle = None
        else:
            batch = state.input_batch
            _cycle.update(num_tokens=batch.num_tokens, padded_tokens=batch.num_tokens_after_padding,
                num_reqs=batch.num_reqs, has_prefill=bool(batch.has_prefill),
                query_lengths=batch.num_scheduled_tokens.tolist(), num_draft_tokens=batch.num_draft_tokens)
        return result
    return wrapped


def sample_tokens_wrapper(original):
    @functools.wraps(original)
    def wrapped(*args, **kwargs):
        global _cycle
        if _cycle is None:
            return original(*args, **kwargs)
        import torch
        try:
            result = original(*args, **kwargs)
            torch.cuda.synchronize()
            row = {k: v for k, v in _cycle.items() if k not in ('spans', 'directory')}
            row.update(pid=os.getpid(), rank=torch.distributed.get_rank(),
                       finished_ns=time.monotonic_ns(),
                       scope='Diagnostic nested event spans include dispatch/idle; NOT exclusive kernel timings or throughput')
            row['spans'] = [dict(name=n, event_ms=a.elapsed_time(b), host_ms=h)
                            for n, a, b, h in _cycle['spans']]
            path = Path(_cycle['directory']) / ('cycles-%d.jsonl' % os.getpid())
            if path.exists() and path.stat().st_size > 12 * 1024**2:
                raise RuntimeError('Diagnostic profile output bound exceeded')
            with path.open('a') as stream:
                stream.write(json.dumps(row) + '\n')
            return result
        finally:
            _cycle = None
    return wrapped


def install(module):
    name = module.__name__
    if name.endswith('.gpu.model_runner'):
        cls = module.GPUModelRunner
        cls.execute_model = execute_wrapper(cls.execute_model)
        cls.sample_tokens = sample_tokens_wrapper(cls.sample_tokens)
        cls.sample = span(cls.sample, 'logits_rejection')
        cls.postprocess_sampled = span(cls.postprocess_sampled, 'kv_logical_commit')
        cls.prepare_inputs = span(cls.prepare_inputs, 'prepare_inputs')
        cls.prepare_attn = span(cls.prepare_attn, 'prepare_attn')
    elif name.endswith('.dspark.speculator'):
        cls = module.DSparkSpeculator
        cls.propose = span(cls.propose, 'propose', stage='draft')
    elif name.endswith('.sparse_attn_indexer'):
        cls = module.SparseAttnIndexer
        cls.forward_hip = span(cls.forward_hip, 'indexer')
    elif name.endswith('.deepseek_v4.amd.rocm'):
        cls = module.DeepseekV4ROCMAiterMLAAttention
        for method in ('forward_mqa', '_forward_decode', '_forward_prefill', '_o_proj'):
            setattr(cls, method, span(getattr(cls, method), method))
    elif name.endswith('.deepseek_v4.amd.rdna.attention'):
        cls = module.DeepseekV4RDNAAttention
        for method in ('forward_mqa', '_forward_decode_rdna', '_forward_prefill', '_o_proj'):
            setattr(cls, method, span(getattr(cls, method), 'rdna_' + method))
        module._hip_sparse_attn_decode = span(module._hip_sparse_attn_decode, 'hip_sparse_decode')
    elif name.endswith('.parallel_state'):
        cls = module.GroupCoordinator
        for method in ('all_reduce', 'all_gather', 'reduce_scatter'):
            setattr(cls, method, span(getattr(cls, method), 'collective_' + method))
    elif name.endswith('.gpu.cudagraph_utils'):
        # Concrete overrides and inherited methods are wrapped only once each.
        for cls in (module.CudaGraphManager, module.ModelCudaGraphManager):
            for method in ('run_pw_graph', 'run_fullgraph'):
                if method in cls.__dict__:
                    setattr(cls, method, span(getattr(cls, method), 'graph_' + method))
