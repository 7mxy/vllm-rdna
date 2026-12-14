"""Reuse A28 modules but profile one category/step with <=128 spans/32 groups.

The measured A28 baseline had only30MiB driver-free. Reuse its complete boot
census, bound event pressure further and decline profiling below16MiB free.
"""
import functools
import hashlib
import json
import os
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parent
if hashlib.sha256((ROOT/"bounded_profile16.py").read_bytes()).hexdigest()!="07a9d44adc972d2fb8274bf1ae86d2785302c245b7c098cf9c33d3eac9ad760d":
    raise RuntimeError("Original bounded profiler changed")
import bounded_profile16 as base

_state=base._s
_state["focus"]="replay_only"
_state["memory_refusals"]=0
_original_admit=base._admit
_original_install=base.install_module
_original_flush=base.flush


def driver_free():
    import torch
    return torch.cuda.mem_get_info()[0]


def admit(args,kwargs):
    control=Path(os.environ["ARM_OUT"])/"profile-control.json"
    if not control.exists():
        return False
    free=driver_free()
    if free<16*1024*1024:
        _state["memory_refusals"]+=1
        (control.parent/("profile-memory-admission-"+str(os.getpid())+".json")).write_text(json.dumps(dict(
            driver_free_bytes=free,minimum_free_bytes=16*1024*1024,refusals=_state["memory_refusals"],gpu_events_created=False)))
        return False
    if not _original_admit(args,kwargs):
        return False
    label=_state["label"]
    index=_state["admitted"][label]-1
    focuses=("moe","attn","shared_mlp","mhc_pre","mhc_post","moe.gemm_det","tp_reduce","replay_only")
    focus="replay_only" if label.startswith("smoke") else focuses[index%len(focuses)]
    _state["focus"]=focus
    _state["label"]=label+":focus="+focus
    return True


def span(name_fn,fn):
    @functools.wraps(fn)
    def timed(*args,**kwargs):
        step=_state["step"]
        focus=_state["focus"]
        if step is None or base._capturing() or focus=="replay_only":
            return fn(*args,**kwargs)
        if callable(name_fn) and focus not in ("tp_reduce","nccl"):
            return fn(*args,**kwargs)
        name=name_fn(args,kwargs) if callable(name_fn) else name_fn
        if not (name==focus or name.startswith(focus+"[")):
            return fn(*args,**kwargs)
        if len(step["spans"])>=128:
            _state["spans_omitted"]+=1
            return fn(*args,**kwargs)
        event=base._event()
        started=time.perf_counter()
        result=fn(*args,**kwargs)
        elapsed=time.perf_counter()-started
        step["spans"].append((name,event,base._event(),elapsed))
        return result
    timed._kp=True
    return timed


def replay(self):
    step=_state["step"]
    if step is None:
        for segment in self.segments:
            segment()
        return
    if len(_state["segment_inventories"])<64:
        _state["segment_inventories"].append(dict(label=_state.get("label"),segments=len(self.segments),
            graphs=getattr(self,"num_graphs",None),eager_breaks=getattr(self,"num_eager_breaks",None)))
    marks=[(None,base._event(),time.perf_counter())]
    stride=max(1,(len(self.segments)+31)//32)
    first=0
    kinds=set()
    for index,segment in enumerate(self.segments):
        segment()
        kinds.add("graph" if getattr(segment,"__self__",None) is not None else "eager")
        if (index+1)%stride==0 or index+1==len(self.segments):
            kind=next(iter(kinds)) if len(kinds)==1 else "mixed"
            marks.append(("seg%03d-%03d:%s"%(first,index,kind),base._event(),time.perf_counter()))
            first=index+1
            kinds.clear()
    step["replays"].append(marks)


def install_module(module):
    _original_install(module)
    path=Path(os.environ["ARM_OUT"])/("bounded-profile-install-"+str(os.getpid())+".json")
    report=json.loads(path.read_text()) if path.exists() else {}
    report.update(event_span_limit=128,replay_group_limit=32,category_per_step=True,
                  minimum_driver_free_bytes=16*1024*1024,census_reused_from="register-a28")
    path.write_text(json.dumps(report))


def flush():
    _original_flush()
    path=Path(os.environ["ARM_OUT"])/("kp-profile-pid"+str(os.getpid())+".json")
    if path.exists():
        report=json.loads(path.read_text())
        report.update(replay_groups_max=32,event_span_limit=128,category_per_step=True,
                      memory_admission_refusals=_state["memory_refusals"],census_reused_from="register-a28",
                      attribution_note="Different categories are sampled on different steps; timings are inclusive and not additive across categories.")
        temporary=path.with_suffix(".v2tmp")
        temporary.write_text(json.dumps(report))
        os.replace(temporary,path)


base._admit=admit
base.span=span
base._replay=replay
base.install_module=install_module
base.flush=flush
install_import_hook=base.install_import_hook
