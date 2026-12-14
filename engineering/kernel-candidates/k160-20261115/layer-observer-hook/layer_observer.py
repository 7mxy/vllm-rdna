"""Observe existing debug-stage boundaries for exactly one prefill row/request.

No graph changes, replacement operators, tensor retention or whole-batch dumps.
The final native-chat prefill position is130842 for the pinned131K fixture.
"""
import functools
import hashlib
import importlib.abc
import json
import os
from pathlib import Path
import sys

MODULE="vllm.models.deepseek_v4.amd.model"
_state=dict(active=False,label=None,row=None,position=None,records=0,bytes=0)
_completed=set()


def find_row(positions,target):
    if not positions:
        return None
    end=1
    while end<len(positions) and positions[end]==positions[end-1]+1:
        end+=1
    for row,value in enumerate(positions[:end]):
        if value==target:
            return row
    return None


def patch(module):
    cls=module.DeepseekV4DecoderLayer
    original_forward=cls.forward
    original_stage=cls._dump_debug_stage
    if getattr(original_forward,"_last_prefill_observer",False):
        return
    out=Path(os.environ["ARM_OUT"])
    (out/("layer-observer-install-"+str(os.getpid())+".json")).write_text(json.dumps(dict(
        installed=True,target_position=130842,original_forward_preserved=True,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),max_records=2048,max_blob_bytes=128*1024*1024)))

    @functools.wraps(original_forward)
    def forward(self,*args,**kwargs):
        if self.layer_idx==0:
            _state["active"]=False
            control=out/"logprob-observer-control.txt"
            if control.exists():
                label=control.read_text().strip()
                if label not in _completed:
                    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
                    if BreakableCUDAGraphCapture.current() is not None:
                        raise RuntimeError("Layer-stage observer must not run during recording")
                    positions=args[1] if len(args)>1 else kwargs["positions"]
                    values=positions.detach().cpu().tolist()
                    target=max(values) if label=="smoke" else 130842
                    row=find_row(values,target)
                    if row is not None:
                        _state.update(active=True,label=label,row=row,position=target)
                        _completed.add(label)
        return original_forward(self,*args,**kwargs)

    @functools.wraps(original_stage)
    def stage(self,name,value):
        original_stage(self,name,value)
        if not _state["active"] or value is None:
            return
        row=_state["row"]
        if value.ndim==0 or row>=value.shape[0]:
            raise RuntimeError("Layer diagnostic row does not exist at stage "+name)
        # Copy only the observed row, never the full prefill batch.
        selected=value[row:row+1].detach().cpu().contiguous()
        import torch
        data=selected.view(torch.uint8).numpy().tobytes()
        if len(data)>65536 or _state["records"]>=2048 or _state["bytes"]+len(data)>128*1024*1024:
            raise RuntimeError("Layer-stage diagnostic resource budget exceeded")
        offset=_state["bytes"]
        with (out/("layer-observer-"+str(os.getpid())+".bin")).open("ab") as stream:
            stream.write(data)
        record=dict(label=_state["label"],position=_state["position"],row=row,layer=self.layer_idx,stage=name,
            full_shape=list(value.shape),selected_shape=list(selected.shape),dtype=str(value.dtype),
            sha256=hashlib.sha256(data).hexdigest(),offset=offset,nbytes=len(data))
        with (out/("layer-observer-"+str(os.getpid())+".jsonl")).open("a") as stream:
            stream.write(json.dumps(record)+"\n")
        _state["records"]+=1
        _state["bytes"]+=len(data)

    forward._last_prefill_observer=True
    cls.forward=forward
    cls._dump_debug_stage=stage


def install():
    if os.environ.get("DSV4_LP_OBSERVER")!="1":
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
