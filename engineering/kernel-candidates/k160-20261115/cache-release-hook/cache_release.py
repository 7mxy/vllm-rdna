"""Release only inactive allocator cache once after actual graph capture.

No new kernel, graph-size, KV-size, precision or determinism setting. Verify
live bytes/private pool reservation and model/KV pointers around the API call.
"""
import functools
import hashlib
import importlib.abc
import json
import os
from pathlib import Path
import sys

FLAG="DSV4_KP_POST_CAPTURE_EMPTY_CACHE"
MODULE="vllm.v1.worker.gpu.model_runner"
_applied=False
_samples=0
_counts={}
_small={}


def pointer_digest(runner):
    model=getattr(runner,"model",None)
    parameters=[]
    if model is not None and hasattr(model,"named_parameters"):
        parameters=[(name,int(tensor.data_ptr())) for name,tensor in model.named_parameters() if tensor.is_cuda]
    kv=[int(tensor.data_ptr()) for tensor in getattr(runner,"kv_caches",[]) if tensor.is_cuda]
    return dict(parameters=hashlib.sha256(json.dumps(sorted(parameters)).encode()).hexdigest(),parameter_count=len(parameters),
                kv=hashlib.sha256(json.dumps(kv).encode()).hexdigest(),kv_count=len(kv))


def view(runner,pointers=False):
    import torch
    from profile_support16 import pool_summary
    free,total=torch.cuda.mem_get_info()
    device=torch.cuda.current_device()
    pools=pool_summary([row for row in torch.cuda.memory_snapshot() if row.get("device")==device])
    result=dict(allocated_bytes=torch.cuda.memory_allocated(),reserved_bytes=torch.cuda.memory_reserved(),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                driver_free_bytes=free,driver_total_bytes=total,allocator_pools=pools)
    if pointers:
        result["pointers"]=pointer_digest(runner)
    return result


def private_pools(snapshot):
    return {key:value["reserved_bytes"] for key,value in snapshot["allocator_pools"].items() if value["kind"]=="graph-private"}


def patch(module):
    cls=module.GPUModelRunner
    original=cls.capture_model
    if getattr(original,"_cache_release30",False):
        return
    out=Path(os.environ["ARM_OUT"])

    @functools.wraps(original)
    def capture(self,*args,**kwargs):
        global _applied
        result=original(self,*args,**kwargs)
        if kwargs.get("profile_only",False) or _applied:
            return result
        import torch
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
        if BreakableCUDAGraphCapture.current() is not None:
            raise RuntimeError("Cache-release study cannot run inside capture")
        torch.cuda.synchronize()
        before=view(self,pointers=True)
        torch.cuda.empty_cache()
        after=view(self,pointers=True)
        _applied=True
        checks=dict(live_allocations_unchanged=before["allocated_bytes"]==after["allocated_bytes"],
                    graph_private_reservation_unchanged=private_pools(before)==private_pools(after),
                    parameter_kv_pointers_unchanged=before["pointers"]==after["pointers"],
                    parameter_kv_pointers_enumerated=before["pointers"]["parameter_count"]>0 and before["pointers"]["kv_count"]>0)
        report=dict(applied=True,before=before,after=after,checks=checks,passed=all(checks.values()),
                    driver_free_gain_bytes=after["driver_free_bytes"]-before["driver_free_bytes"],
                    torch_reserved_reduction_bytes=before["reserved_bytes"]-after["reserved_bytes"],
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    note="One standard allocator-cache release; no claim that reserved-but-unused bytes equal physical free memory")
        with (out/("cache-release-"+str(os.getpid())+".json")).open("x") as stream:
            json.dump(report,stream,indent=2)
        if not report["passed"]:
            raise RuntimeError("Cache-release live-state preservation check failed")
        return result
    capture._cache_release30=True
    cls.capture_model=capture
    original_execute=cls.execute_model

    @functools.wraps(original_execute)
    def execute(self,*args,**kwargs):
        global _samples
        result=original_execute(self,*args,**kwargs)
        control=out/"cache-release-control.json"
        if not control.exists() or _samples>=96:
            return result
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
        if BreakableCUDAGraphCapture.current() is not None:
            return result
        label=json.loads(control.read_text())["label"]
        _counts[label]=_counts.get(label,0)+1
        scheduled=args[0] if args else kwargs.get("scheduler_output")
        tokens=int(getattr(scheduled,"total_num_scheduled_tokens",0))
        tiny=0<tokens<=16 and _small.get(label,0)<4
        if tiny:
            _small[label]=_small.get(label,0)+1
        if _counts[label]!=1 and _counts[label]%64 and not tiny:
            return result
        _samples+=1
        record=dict(label=label,execute_count=_counts[label],scheduled_tokens=tokens,memory=view(self))
        with (out/("cache-release-memory-"+str(os.getpid())+".jsonl")).open("a") as stream:
            stream.write(json.dumps(record)+"\n")
        return result
    cls.execute_model=execute


def install():
    if os.environ.get(FLAG)!="1":
        return
    previous=tuple(sys.meta_path)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,fullname,path=None,target=None):
            if fullname!=MODULE:
                return None
            for finder in previous:
                method=getattr(finder,"find_spec",None)
                spec=method(fullname,path,target) if method else None
                if spec is None:
                    continue
                loader=spec.loader
                class Loader(importlib.abc.Loader):
                    def create_module(self,spec):
                        return loader.create_module(spec) if hasattr(loader,"create_module") else None
                    def exec_module(self,module):
                        loader.exec_module(module)
                        patch(module)
                spec.loader=Loader()
                return spec
            return None
    sys.meta_path.insert(0,Finder())
    if MODULE in sys.modules:
        patch(sys.modules[MODULE])
