"""Low-retention capture census and allocator ledger: metadata only, default off.

Never retain input/output tensors, enable allocator history, allocate GPU
workspaces, or query memory from inside a breakable capture context.
"""
import collections
import functools
import json
import os
from pathlib import Path
import sys
import time

_phase=[]
_ledger_records=0
_capture_records=0
_parameters={}
_last_known={}


def pool_summary(segments):
    groups={}
    for segment in segments:
        raw=segment.get("segment_pool_id")
        pool=None if raw is None else (tuple(raw) if isinstance(raw,(tuple,list)) else (raw,))
        key="unclassified" if pool is None else str(pool)
        kind="unclassified" if pool is None else ("default" if all(item==0 for item in pool) else "graph-private")
        group=groups.setdefault(key,dict(kind=kind,segments=0,reserved_bytes=0,allocated_bytes=0,active_bytes=0))
        group["segments"]+=1
        for field,source in (("reserved_bytes","total_size"),("allocated_bytes","allocated_size"),("active_bytes","active_size")):
            group[field]+=int(segment.get(source,0))
    return groups


def capturing():
    module=sys.modules.get("vllm.compilation.breakable_cudagraph")
    return module is not None and module.BreakableCUDAGraphCapture.current() is not None


def storage_summary(runner):
    import torch
    device=torch.cuda.current_device()

    def key(tensor):
        if not isinstance(tensor,torch.Tensor) or not tensor.is_cuda or tensor.device.index!=device:
            return None
        try:
            storage=tensor.untyped_storage()
            return (device,int(storage.data_ptr()),int(storage.nbytes()))
        except (RuntimeError,NotImplementedError):
            return None

    identity=id(runner)
    if identity not in _parameters:
        roots=[]
        model=getattr(runner,"model",None)
        if isinstance(model,torch.nn.Module):
            roots.append(model)
        speculator=getattr(runner,"speculator",None)
        if speculator is not None:
            roots.extend(value for value in vars(speculator).values() if isinstance(value,torch.nn.Module))
        parameter_keys=set()
        buffer_keys=set()
        for model in roots:
            for tensor in model.parameters():
                item=key(tensor)
                if item is not None:
                    parameter_keys.add(item)
            for tensor in model.buffers():
                item=key(tensor)
                if item is not None:
                    buffer_keys.add(item)
        _parameters[identity]=(parameter_keys,buffer_keys)
    parameter_keys,buffer_keys=_parameters[identity]
    seen=set(parameter_keys)
    result=dict(parameter_storage_bytes=sum(item[2] for item in parameter_keys),parameter_storages=len(parameter_keys))
    kv=set()
    for tensor in getattr(runner,"kv_caches",[]):
        item=key(tensor)
        if item is not None and item not in seen:
            kv.add(item)
    seen.update(kv)
    result["kv_storage_bytes"]=sum(item[2] for item in kv)
    result["kv_storages"]=len(kv)
    buffers=buffer_keys-seen
    seen.update(buffers)
    result["module_nonparameter_buffer_bytes"]=sum(item[2] for item in buffers)
    visited=set()
    other=set()
    nodes=0

    def walk(value,depth):
        nonlocal nodes
        if nodes>=8192 or id(value) in visited:
            return
        nodes+=1
        visited.add(id(value))
        if isinstance(value,torch.Tensor):
            item=key(value)
            if item is not None and item not in seen:
                other.add(item)
            return
        if depth<=0 or isinstance(value,torch.nn.Module):
            return
        if isinstance(value,dict):
            values=value.values()
        elif isinstance(value,(tuple,list)):
            values=value
        elif type(value).__module__.startswith("vllm") and hasattr(value,"__dict__"):
            values=vars(value).values()
        else:
            return
        for index,item in enumerate(values):
            if index>=2048:
                break
            walk(item,depth-1)

    walk(vars(runner),4)
    result["runner_nonmodule_buffer_bytes"]=sum(item[2] for item in other)
    result["runner_buffer_walk_nodes"]=nodes
    result["runner_buffer_walk_truncated"]=nodes>=8192
    result["reachable_storage_bytes"]=sum(item[2] for item in seen|other)
    result["loader_reported_model_memory_usage_bytes"]=int(getattr(runner,"model_memory_usage",0) or 0)
    return result


def memory_sample(phase,runner=None):
    global _ledger_records,_last_known
    if os.environ.get("DSV4_KP_LEDGER16")!="1" or _ledger_records>=160:
        return
    import torch
    _ledger_records+=1
    row=dict(phase=phase,phase_stack=list(_phase),time_ns=time.time_ns(),cuda_initialised=torch.cuda.is_initialized())
    try:
        if capturing():
            row["skipped_during_capture"]=True
        elif torch.cuda.is_initialized():
            if runner is not None:
                _last_known=storage_summary(runner)
            free,total=torch.cuda.mem_get_info()
            allocated=torch.cuda.memory_allocated()
            reserved=torch.cuda.memory_reserved()
            snapshot=torch.cuda.memory_snapshot()
            pools=pool_summary([segment for segment in snapshot if segment.get("device")==torch.cuda.current_device()])
            del snapshot
            row.update(device=torch.cuda.current_device(),allocated_bytes=allocated,reserved_bytes=reserved,
                reserved_minus_allocated_bytes=reserved-allocated,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),driver_free_bytes=free,driver_total_bytes=total,
                driver_used_bytes=total-free,driver_used_minus_torch_reserved_bytes=total-free-reserved,
                allocator_pools=pools,reachable_storages=dict(_last_known),
                unattributed_torch_allocated_bytes=allocated-_last_known.get("reachable_storage_bytes",0),
                attribution_note="Storage categories are deduplicated reachable tensors; graph-pool bytes overlap the allocator view. Unattributed bytes include native workspace/static buffers/padding. Reserved-minus-allocated is not driver-free memory.")
    except Exception as exc:
        row["error"]=repr(exc)
    path=Path(os.environ["ARM_OUT"])/("memory-ledger-"+str(os.getpid())+".jsonl")
    with path.open("a") as stream:
        stream.write(json.dumps(row)+"\n")


def install_runner_ledger(cls,profile_state):
    for name in ("load_model","initialize_kv_cache","profile_run","profile_cudagraph_memory","capture_model"):
        if not hasattr(cls,name):
            continue
        original=getattr(cls,name)
        if getattr(original,"_ledger16",False):
            continue

        def make(original,name):
            @functools.wraps(original)
            def wrapped(self,*args,**kwargs):
                phase=name+":profile_only="+str(kwargs.get("profile_only",False))
                _phase.append(phase)
                memory_sample(phase+":before",self)
                try:
                    return original(self,*args,**kwargs)
                finally:
                    # Parameter roots are complete only after load_model.
                    if name=="load_model":
                        _parameters.pop(id(self),None)
                    memory_sample(phase+":after",self)
                    _phase.pop()
            wrapped._ledger16=True
            return wrapped
        setattr(cls,name,make(original,name))
    original=cls.execute_model
    if not getattr(original,"_ledger16",False):
        @functools.wraps(original)
        def execute(self,*args,**kwargs):
            count=profile_state.get("admitted_total",0)
            result=original(self,*args,**kwargs)
            if profile_state.get("admitted_total",0)!=count:
                memory_sample("profiled-step:"+str(profile_state.get("label")),self)
            return result
        execute._ledger16=True
        cls.execute_model=execute


def install_capture_census(module):
    if os.environ.get("DSV4_KP_CENSUS16")!="1":
        return
    cls=module.BreakableCUDAGraphWrapper
    original=cls._capture
    if getattr(original,"_census16",False):
        return
    from torch.utils._python_dispatch import TorchDispatchMode
    import torch

    class CountMode(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.counts=collections.Counter()
            self.overflow=0
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            metadata=[]
            def visit(value):
                if len(metadata)>=4:
                    return
                if isinstance(value,torch.Tensor):
                    metadata.append(str(value.dtype)+":"+str(tuple(value.shape)))
                elif isinstance(value,(tuple,list)):
                    for item in value:
                        visit(item)
                elif isinstance(value,dict):
                    for item in value.values():
                        visit(item)
            visit(args)
            visit(kwargs or {})
            key=(str(func),tuple(metadata))
            if key in self.counts or len(self.counts)<4096:
                self.counts[key]+=1
            else:
                self.overflow+=1
            return func(*args,**(kwargs or {}))

    @functools.wraps(original)
    def capture(self,entry,args,kwargs):
        global _capture_records
        if _capture_records>=32:
            return original(self,entry,args,kwargs)
        _capture_records+=1
        index=_capture_records
        descriptor=entry.batch_descriptor
        mode=CountMode()
        memory_sample("graph-capture:"+str(index)+":before")
        error=None
        try:
            with mode:
                return original(self,entry,args,kwargs)
        except Exception as exc:
            error=repr(exc)
            raise
        finally:
            report=dict(index=index,num_tokens=getattr(descriptor,"num_tokens",None),num_reqs=getattr(descriptor,"num_reqs",None),
                runnable=type(self.runnable).__module__+"."+type(self.runnable).__name__,phase_stack=list(_phase),
                graph_segments=len(entry.capture.segments) if entry.capture else None,error=error,overflow_ops=mode.overflow,
                caveat="Capture-time logical dispatch census, not a retained tensor trace or dynamic runtime kernel count",
                ops=[dict(name=name,inputs=inputs,count=count) for (name,inputs),count in mode.counts.most_common()])
            path=Path(os.environ["ARM_OUT"])/("dispatch-census-"+str(os.getpid())+"-"+str(index)+".json")
            with path.open("x") as stream:
                json.dump(report,stream,indent=2)
            memory_sample("graph-capture:"+str(index)+":after")
    capture._census16=True
    cls._capture=capture
