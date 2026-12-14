"""Diagnostic-only eager event observer. Importing this module opens no GPU."""
import functools
import hashlib
import json
import os
from pathlib import Path
import threading
import time

from .core import coverage, require, union_ms
from .memory_admission import Capacity,UnsafeMemory,TelemetryUnavailable,BUDGET,PAIRS

LOCAL = threading.local()
INSTALLED = set()


def method_wrapper(fn, name):
    """Keep eager calls guarded and preserve StageJ's one-link scope contract.

    StageJ intentionally unwraps the canonical _o_proj scope once before
    installing its existing graph-safe scope. An extra diagnostic link must
    not hide that same public target. Normal calls ALWAYS invoke fn, never its
    __wrapped__ target. StageJ may remove this optional sub-timer, as intended;
    the original projection and the outer attention timer are unaffected.
    """
    @functools.wraps(fn)
    def wrapped(self, *args, **kwargs):
        obs = getattr(LOCAL, "observer", None)
        if obs and obs.control and getattr(LOCAL, "layer", -1) in obs.control["layers"]:
            return obs.timed(name, fn, (self, *args), kwargs)
        return fn(self, *args, **kwargs)
    if name == "_o_proj":
        wrapped.__wrapped__ = getattr(fn, "__wrapped__", fn)
    return wrapped


class Observer:
    def __init__(self, torch, out):
        self.torch, self.out = torch, Path(out)
        self.case, self.step = None, 0
        self.events, self.gathers, self.csrs = [], [], []
        self.sparse_inputs = {}
        self.control = None
        self.previous = {}
        self.pair_count = 0
        self.memory = None
        self.diagnostic_failure = None

    def fail(self, category, error):
        self.diagnostic_failure=dict(failure_class=category,error=str(error),case=self.case,step=self.step,
                                     pid=os.getpid(),diagnostic_only=True,unsafe=False)
        self.control=None  # Disable diagnostics, not original model execution.

    def event(self):
        return self.torch.cuda.Event(enable_timing=True)

    def timed(self, name, fn, args, kwargs):
        if self.control is None or self.torch.cuda.is_current_stream_capturing():
            return fn(*args, **kwargs)
        stream = self.torch.cuda.current_stream()
        if self.pair_count>=PAIRS:
            self.fail('diagnostic_event_budget','Event budget exceeded; no partial timing accepted')
            return fn(*args,**kwargs)
        index=self.pair_count
        self.pair_count += 1
        start, stop = self.memory.pair(index) if self.memory is not None else (self.event(),self.event())
        start.record(stream)
        host = time.perf_counter()
        result = fn(*args, **kwargs)  # Original exactly once, arguments unchanged.
        host = (time.perf_counter() - host) * 1000
        end_stream = int(self.torch.cuda.current_stream().cuda_stream)
        stop.record(stream)
        self.events.append(dict(name=name, start=start, stop=stop,
                                stream=int(stream.cuda_stream), host_enqueue_ms=host,
                                layer=getattr(LOCAL,"layer",None), prefix=getattr(LOCAL,"prefix",None)))
        self.events[-1]["call_changed_stream"] = end_stream != int(stream.cuda_stream)
        return result

    def snapshot_gather(self, args, kwargs):
        # Pin metadata values before DSpark/next-layer buffers can be reused.
        names = ("out", "k_cache", "seq_lens", "gather_lens", "block_table", "block_size", "offset")
        bound = dict(zip(names, args))
        bound.update(kwargs)
        saved = dict(bound)
        def geometry(tensor):
            return dict(shape=tuple(int(v) for v in tensor.shape),element_size=tensor.element_size(),
                        stride0=tensor.stride(0),data_ptr=tensor.data_ptr())
        saved['out_geometry']=geometry(saved.pop('out'))
        saved['cache_geometry']=geometry(saved.pop('k_cache'))
        saved["table_original_base"] = saved["block_table"].data_ptr()
        saved["table_original_stride0"] = saved["block_table"].stride(0)*saved["block_table"].element_size()
        needed=sum(saved[key].numel()*saved[key].element_size() for key in ('seq_lens','gather_lens','block_table') if saved.get(key) is not None)
        if self.memory is not None and self.memory.retained+needed>BUDGET:
            self.fail('diagnostic_retention_budget','Metadata would exceed demonstrated32MiB capacity')
            return
        def clone_metadata():
            for key in ("seq_lens", "gather_lens", "block_table"):
                if saved.get(key) is not None:
                    saved[key] = saved[key].detach().clone()
        self.timed("diagnostic_metadata_copy", clone_metadata, (), {})
        if self.memory is not None and not self.memory.claim([saved[key] for key in ('seq_lens','gather_lens','block_table') if saved.get(key) is not None]):
            self.fail('diagnostic_retention_budget','Cloned metadata exceeds capacity');return
        self.gathers.append((LOCAL.layer, saved))

    def harvest(self, step_start, step_end, step_streams):
        sync_start = time.perf_counter()
        step_end.synchronize()  # AFTER original execute_model and all timed regions.
        for row in self.events:
            row["stop"].synchronize()  # Handles a distinct observed stream explicitly.
        sync_wall = (time.perf_counter() - sync_start) * 1000
        timings = []
        for row in self.events:
            timings.append(dict(name=row["name"], stream=row["stream"],
                gpu_ms=row["start"].elapsed_time(row["stop"]),
                start_ms=step_start.elapsed_time(row["start"]),
                end_ms=step_start.elapsed_time(row["stop"]), host_enqueue_ms=row["host_enqueue_ms"],
                layer=row["layer"], prefix=row["prefix"], call_changed_stream=row["call_changed_stream"]))
        total = step_start.elapsed_time(step_end)
        attention = [r for r in timings if r["name"].startswith("attention.forward:")]
        layers = {r["name"].split(":", 1)[1] for r in attention}
        streams = {r["stream"] for r in timings} | set(step_streams)
        complete = len(layers) == 43 and len(streams) == 1 and not any(r["call_changed_stream"] for r in timings)
        spans = [(r["start_ms"], r["end_ms"]) for r in attention]
        valid_offsets = all(0 <= a <= b <= total+0.1 for a,b in spans)
        complete = complete and valid_offsets
        inclusive = union_ms(spans) if valid_offsets else None
        record = dict(case=self.case, step=self.step, pid=os.getpid(), rank=os.environ.get("RANK"),
            execution="eager", stages=timings, step_gpu_ms_instrumented=total,
            observed_attention_layer_prefixes=sorted(layers), attention_interval_union_ms=inclusive,
            attention_share=(inclusive / total if complete and total else None),
            attention_share_status="MEASURED UNDER INSTRUMENTATION" if complete else "UNRESOLVED: missing layers or multiple streams",
            post_timing_synchronization_wall_ms=sync_wall,
            graph_capture_and_replay="NOT TIMED; no Python wrapper attribution inside replay",
            caveat="Nested intervals are not additive. Outer/step intervals include diagnostic metadata copies and host event/launch gaps. Compare unarmed/profiled identical-case wall times to assess perturbation.",
            allocator=dict(allocated=self.torch.cuda.memory_allocated(), reserved=self.torch.cuda.memory_reserved(),
                           max_allocated=self.torch.cuda.max_memory_allocated()), coverage=[])
        if self.memory is not None:
            record['admission']=self.memory.last
            record['retained_diagnostic_payload_bytes']=self.memory.retained
        harvest_start = time.perf_counter()
        for layer, flat, ptr, capacity in self.csrs:
            pointers = ptr.detach().cpu().tolist()
            require(pointers and pointers[0] == 0 and 0 <= pointers[-1] <= flat.numel(), "Invalid CSR extent")
            require(pointers[-1] <= 1048576, "CSR copy budget exceeded; cannot sample/truncate")
            consumed = flat[:pointers[-1]].detach().cpu().tolist()
            segments = []
            full_sequence_lengths = []
            require(sum(item[0] == layer for item in self.csrs) == 1,
                    "Multiple CSR chunks for same layer require explicit per-chunk mapping; refusing ambiguous coverage")
            for gather_layer, b in self.gathers:
                if gather_layer != layer:
                    continue
                lengths = b["seq_lens"].cpu().tolist()
                counts = b["gather_lens"].cpu().tolist() if b.get("gather_lens") is not None else lengths
                if b.get("gather_lens") is not None:
                    full_sequence_lengths.extend(lengths)
                tables = b["block_table"].cpu().tolist()
                # Retain only CPU geometry, never the potentially large gather
                # workspace. Legacy tensor form is accepted for CPU fixtures.
                def geometry(tensor):
                    return dict(shape=tuple(tensor.shape),element_size=tensor.element_size(),stride0=tensor.stride(0),data_ptr=tensor.data_ptr())
                out=b.get('out_geometry') or geometry(b['out'])
                cache=b.get('cache_geometry') or geometry(b['k_cache'])
                require(cache['element_size'] == 1 and out['shape'][-1] == 512, "Unrecognised cache payload contract")
                for req, (length, count) in enumerate(zip(lengths, counts)):
                    segments.append(dict(row_start=req * out['shape'][1] + b["offset"], count=count,
                        sequence_start=length-count, block_size=b["block_size"], block_table=tables[req],
                        physical_blocks=cache['shape'][0], block_stride=cache['stride0']*cache['element_size'],
                        cache_base=cache['data_ptr'], table_base=b["table_original_base"],
                        table_request_offset=req*b["table_original_stride0"],
                        output_row_bytes=out['shape'][-1]*out['element_size']))
            key = (self.case, layer)
            stats, physical, raw = coverage(consumed, pointers, capacity_rows=capacity,
                segments=segments, previous_physical=self.previous.get(key))
            stats["allocated_CSR_capacity_entries"] = flat.numel()
            stats["unused_capacity_entries"] = flat.numel()-pointers[-1]
            native = self.sparse_inputs.get(layer)
            require(native is not None and native["indices_ptr"] == flat.data_ptr() and
                    native["indptr_ptr"] == ptr.data_ptr() and native["num_kv"] == capacity,
                    "Observed CSR is not the native sparse consumer input")
            stats["native_consumer"] = native
            stats["source_model_sparse_KV_requested_bytes"] = (
                stats["valid_reference_entries"] * native["kv_row_bytes"] * (native["heads"]//4)
                if native["heads"] % 4 == 0 else None)
            stats["sparse_request_model_note"] = "Source-model only: HEADS_PER_CTA=4 and one staged row per valid entry/CTA, not ISA/DRAM traffic; consumer bindings and source must be verified"
            self.previous[key] = physical
            stem = f"{self.case}-step{self.step}-L{layer}-pid{os.getpid()}"
            (self.out / (stem + "-csr.bin")).write_bytes(raw)
            (self.out / (stem + "-csr.json")).write_text(json.dumps(dict(
                indptr=pointers, segments=segments, capacity_rows=capacity, statistics=stats), indent=2))
            record["coverage"].append(dict(layer=layer, statistics=stats, csr_file=stem+"-csr.bin",
                max_full_sequence_length=max(full_sequence_lengths) if full_sequence_lengths else None))
        record["diagnostic_harvest_host_ms"] = (time.perf_counter()-harvest_start)*1000
        path = self.out / f"{self.case}-step{self.step}-pid{os.getpid()}.json"
        require(not path.exists(), "Attempt must be fresh")
        path.write_text(json.dumps(record, indent=2))


def install_attention(module):
    """Wrap actual loaded objects after the existing production import hooks."""
    cls = module.DeepseekV4RDNAAttention
    if "attention" in INSTALLED:
        return
    INSTALLED.add("attention")
    import inspect
    capabilities = {}
    for name in ("forward","_forward_prefill","_sparse_indexer_and_attn","_o_proj"):
        fn = inspect.unwrap(getattr(cls,name)) if hasattr(cls,name) else None
        path = getattr(getattr(fn,"__code__",None),"co_filename",None)
        capabilities[name] = dict(present=fn is not None, module=getattr(fn,"__module__",None),
            qualname=getattr(fn,"__qualname__",None), file=path,
            source_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest() if path and Path(path).is_file() else None)
    (Path(os.environ["J46_EVIDENCE_DIR"]) / f"attention-bindings-{os.getpid()}.json").write_text(
        json.dumps(dict(module_file=module.__file__, bindings=capabilities),indent=2))
    original = cls.forward
    @functools.wraps(original)
    def forward(self, *args, **kwargs):
        obs = getattr(LOCAL, "observer", None)
        if obs is None or obs.control is None:
            return original(self, *args, **kwargs)
        hidden = kwargs.get("hidden_states", args[1] if len(args)>1 else None)
        if hidden is None or hidden.shape[0] <= 16:
            return original(self, *args, **kwargs)  # Separate short draft/decode from target prefill.
        old, old_prefix = getattr(LOCAL, "layer", None), getattr(LOCAL,"prefix",None)
        LOCAL.layer = getattr(self, "_debug_layer_idx", -1)
        LOCAL.prefix = self.prefix
        try:
            return obs.timed("attention.forward:"+self.prefix, original, (self, *args), kwargs)
        finally:
            LOCAL.layer = old
            LOCAL.prefix = old_prefix
    cls.forward = forward
    for attr in ("_forward_prefill", "_sparse_indexer_and_attn", "_o_proj"):
        if hasattr(cls, attr):
            setattr(cls, attr, method_wrapper(getattr(cls, attr), attr))
    for attr, name in (("dequantize_and_gather_k_cache", "gather_dequant_materialize"),
                       ("combine_topk_swa_indices", "combine_indices"),
                       ("_canonicalize_sparse_indices", "canonicalize_indices"),
                       ("build_ragged_indices_from_dense", "csr_pack")):
        fn = getattr(module, attr)
        @functools.wraps(fn)
        def call(*args, _fn=fn, _name=name, **kwargs):
            obs = getattr(LOCAL, "observer", None)
            if not (obs and obs.control and getattr(LOCAL, "layer", None) is not None):
                return _fn(*args, **kwargs)
            result = obs.timed(_name, _fn, args, kwargs)
            try:
                if obs.control and _name == "gather_dequant_materialize" and LOCAL.layer in obs.control["layers"]:
                    obs.snapshot_gather(args, kwargs)
                elif obs.control and _name == "csr_pack" and LOCAL.layer in obs.control["layers"]:
                    capacity = kwargs.get("num_rows", args[2] if len(args)>2 else -1)
                    if obs.memory is not None and not obs.memory.claim([result[0],result[1]]):
                        obs.fail('diagnostic_retention_budget','CSR retention exceeds capacity')
                    else: obs.csrs.append((LOCAL.layer, result[0], result[1], capacity))
            except (KeyError,ValueError,TypeError,AttributeError) as exc:
                obs.fail('diagnostic_metadata',repr(exc))
            return result
        setattr(module, attr, call)
    fn = module.rdna_ops.sparse_mla_prefill
    def sparse(*args, **kwargs):
        obs = getattr(LOCAL, "observer", None)
        if obs and obs.control and getattr(LOCAL, "layer", None) is not None:
            result = obs.timed("sparse_attention_kernel_inclusive", fn, args, kwargs)
            if obs.control and LOCAL.layer in obs.control["layers"]:
                names = ("q","kv","indices","indptr","num_kv","scale","attn_sink","out")
                b = dict(zip(names,args))
                b.update(kwargs)
                obs.sparse_inputs[LOCAL.layer] = dict(indices_ptr=b["indices"].data_ptr(),
                    indptr_ptr=b["indptr"].data_ptr(),num_kv=b["num_kv"],heads=b["q"].shape[1],
                    kv_row_bytes=b["kv"].shape[-1]*b["kv"].element_size(),
                    callable_module=getattr(fn,"__module__",None), callable_name=getattr(fn,"__qualname__",None))
            return result
        return fn(*args, **kwargs)
    module.rdna_ops.sparse_mla_prefill = sparse


def install_runner(module):
    if "runner" in INSTALLED:
        return
    INSTALLED.add("runner")
    import torch
    obs = Observer(torch, os.environ["J46_EVIDENCE_DIR"])
    obs.memory=Capacity(torch)
    original = module.GPUModelRunner.execute_model
    @functools.wraps(original)
    def execute(self, *args, **kwargs):
        control_file = Path(os.environ["J46_CONTROL"])
        control = json.loads(control_file.read_text()) if control_file.exists() else None
        if not control or torch.cuda.is_current_stream_capturing():
            return original(self, *args, **kwargs)
        require(control["mode"] == "profile" and set(control["layers"]) == {2,3,42}, "Unexpected admission plan")
        if obs.case != control["case"]:
            obs.case, obs.step = control["case"], 0
        obs.step += 1
        if obs.step not in control["steps"]:
            return original(self, *args, **kwargs)
        require(len(control["steps"]) == 2, "Exactly two adjacent admitted steps required")
        require(control["steps"][1] == control["steps"][0]+1 and 1 <= control["steps"][0] < 300,
                "Invalid adjacent-step plan")
        require(control["case"] in {"prefill32k", "prefill131k"}, "Unknown workload tag")
        obs.events, obs.gathers, obs.csrs, obs.pair_count, obs.sparse_inputs = [], [], [], 0, {}
        obs.diagnostic_failure=None
        admission_file=obs.out/f'{obs.case}-admission-step{obs.step}-pid{os.getpid()}.json'
        try:
            admission=obs.memory.prepare()
        except UnsafeMemory:
            admission_file.write_text(json.dumps(obs.memory.last,indent=2));raise
        except (TelemetryUnavailable,OSError,ValueError) as exc:
            admission_file.write_text(json.dumps(obs.memory.last,indent=2))
            obs.fail('memory_accounting',repr(exc))
            (obs.out/f'diagnostic-failure-{obs.case}-step{obs.step}-pid{os.getpid()}.json').write_text(json.dumps(obs.diagnostic_failure,indent=2))
            return original(self,*args,**kwargs)
        admission_file.write_text(json.dumps(admission,indent=2))
        obs.control, LOCAL.observer = control, obs
        start,end=obs.memory.pair(PAIRS)
        start_stream = int(torch.cuda.current_stream().cuda_stream)
        start.record()
        try:
            result = original(self, *args, **kwargs)
            end_stream = int(torch.cuda.current_stream().cuda_stream)
            end.record()
            obs.control = None
            if not obs.diagnostic_failure:
                try: obs.harvest(start, end, (start_stream,end_stream))
                except (ValueError,KeyError,TypeError,AttributeError) as exc: obs.fail('diagnostic_metadata',repr(exc))
            if obs.diagnostic_failure:
                (obs.out/f'diagnostic-failure-{obs.case}-step{obs.step}-pid{os.getpid()}.json').write_text(json.dumps(obs.diagnostic_failure,indent=2))
            return result
        finally:
            obs.control, LOCAL.observer = None, None
            obs.csrs.clear();obs.gathers.clear();obs.sparse_inputs.clear();obs.events.clear()
    module.GPUModelRunner.execute_model = execute
