"""Probe the exact HC-head FP32 gate SGEMM; consume its original first result.

Same-input diagnostic repeats are not performance evidence or replacements.
Full normalized gate input and weights are saved for a small isolated reproducer.
"""
import functools
import hashlib
import importlib.abc
import json
import os
from pathlib import Path
import sys

HC="vllm.model_executor.kernels.mhc.triton"
NORM="vllm.model_executor.layers.layernorm"
_calls=0
_ready=None


def raw(tensor):
    import torch
    return tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def save(out,stem,suffix,tensor):
    data=raw(tensor)
    with (out/(stem+"-"+suffix+".bin")).open("xb") as stream:
        stream.write(data)
    return dict(shape=list(tensor.shape),dtype=str(tensor.dtype),sha256=hashlib.sha256(data).hexdigest(),nbytes=len(data),file=stem+"-"+suffix+".bin")


def patch_hc(module):
    original=module.hc_head_reduce_triton_kernel
    if getattr(original,"_tail_observer",False):
        return
    outdir=Path(os.environ["ARM_OUT"])
    (outdir/("hc-tail-install-"+str(os.getpid())+".json")).write_text(json.dumps(dict(installed=True,returns_first_original=True,max_calls=4,max_input_bytes_per_call=512*16384*4)))

    @functools.wraps(original)
    def observed(x,hc_fn,hc_scale,hc_base,out,norm_eps,hc_eps):
        global _calls,_ready
        import layer_observer_v3
        state=layer_observer_v3.impl._state
        if not state["active"] or _calls>=4:
            return original(x,hc_fn,hc_scale,hc_base,out,norm_eps,hc_eps)
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
        if BreakableCUDAGraphCapture.current() is not None:
            raise RuntimeError("HC-tail diagnostic must not run during recording")
        import torch
        import torch.nn.functional as F
        label,row=state["label"],state["row"]
        if x.ndim!=3 or tuple(x.shape[1:])!=(4,4096) or x.shape[0]>512 or not 0<=row<x.shape[0]:
            raise RuntimeError("HC-tail diagnostic shape budget exceeded")
        _calls+=1
        stem="hc-tail-"+str(os.getpid())+"-"+str(_calls)
        record=dict(label=label,row=row,call=_calls,stem=stem,input_shape=list(x.shape),norm_eps=norm_eps,hc_eps=hc_eps,
                    hc_scale=hc_scale.detach().cpu().reshape(-1).tolist(),hc_base=hc_base.detach().cpu().reshape(-1).tolist())
        record["hidden_row"]=save(outdir,stem,"hidden-row",x[row])
        prior=F.linear
        projection=[]

        def linear(input,weight,bias=None):
            if input.dtype!=torch.float32 or weight.dtype!=torch.float32 or input.ndim!=2 or input.shape[1]!=16384 or tuple(weight.shape)!=(4,16384) or bias is not None:
                raise RuntimeError("Unexpected HC-head gate projection contract")
            if projection:
                raise RuntimeError("More than one HC gate projection in one operation")
            saved_input=save(outdir,stem,"gate-input",input)
            saved_weight=save(outdir,stem,"gate-weight",weight)
            first=prior(input,weight,bias)
            second=prior(input,weight,bias)
            third=prior(input,weight,bias)
            outputs=[save(outdir,stem,"gate-output"+str(i),value) for i,value in enumerate((first,second,third))]
            projection.append(dict(input=saved_input,weight=saved_weight,outputs=outputs,
                paired_exact=len({item["sha256"] for item in outputs})==1,
                input_unchanged=hashlib.sha256(raw(input)).hexdigest()==saved_input["sha256"],
                normalized_row=save(outdir,stem,"normalized-row",input[row])))
            return first

        F.linear=linear
        try:
            result=original(x,hc_fn,hc_scale,hc_base,out,norm_eps,hc_eps)
        finally:
            if F.linear is linear:
                F.linear=prior
        if len(projection)!=1:
            raise RuntimeError("No observed HC gate projection")
        record["projection"]=projection[0]
        record["collapse_output_row"]=save(outdir,stem,"collapse-row",out[row])
        record["hidden_input_unchanged"]=hashlib.sha256(raw(x[row])).hexdigest()==record["hidden_row"]["sha256"]
        with (outdir/("hc-tail-"+str(os.getpid())+".jsonl")).open("a") as stream:
            stream.write(json.dumps(record)+"\n")
        _ready=dict(label=label,row=row,call=_calls,stem=stem)
        return result
    observed._tail_observer=True
    module.hc_head_reduce_triton_kernel=observed


def patch_norm(module):
    cls=module.RMSNorm
    original=cls.forward
    if getattr(original,"_tail_norm_observer",False):
        return
    outdir=Path(os.environ["ARM_OUT"])

    @functools.wraps(original)
    def observed(self,x,*args,**kwargs):
        global _ready
        if _ready is None:
            return original(self,x,*args,**kwargs)
        record=_ready
        _ready=None
        row=record["row"]
        if x.ndim!=2 or x.shape[1]!=4096 or not 0<=row<x.shape[0]:
            raise RuntimeError("Unexpected final RMSNorm diagnostic shape")
        record=dict(record,input=save(outdir,record["stem"],"norm-input-row",x[row]))
        result=original(self,x,*args,**kwargs)
        tensor=result[0] if isinstance(result,tuple) else result
        record["output"]=save(outdir,record["stem"],"norm-output-row",tensor[row])
        weight=getattr(self,"weight",None)
        if weight is not None:
            record["weight"]=save(outdir,record["stem"],"norm-weight",weight)
        with (outdir/("hc-tail-norm-"+str(os.getpid())+".jsonl")).open("a") as stream:
            stream.write(json.dumps(record)+"\n")
        return result
    observed._tail_norm_observer=True
    cls.forward=observed


def install():
    if os.environ.get("DSV4_LP_OBSERVER")!="1":
        return
    patches={HC:patch_hc,NORM:patch_norm}
    previous=tuple(sys.meta_path)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,fullname,path=None,target=None):
            if fullname not in patches:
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
                        patches[module.__name__](module)
                spec.loader=Loader()
                return spec
            return None
    sys.meta_path.insert(0,Finder())
    for name,callback in patches.items():
        if name in sys.modules:
            callback(sys.modules[name])
