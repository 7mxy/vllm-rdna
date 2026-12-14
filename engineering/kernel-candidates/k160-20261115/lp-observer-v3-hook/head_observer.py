"""Bounded LM-head input/output hashes; preserve the complete production hook chain."""
import functools
import hashlib
import json
import os
from pathlib import Path
import sys

MODULE="vllm.model_executor.layers.logits_processor"
_calls=0
_first=set()


def patch(module):
    cls=module.LogitsProcessor
    original=cls._apply_head
    if getattr(original,"_head_observer",False):
        return
    if not getattr(original,"_kp_lmhead_seq",False):
        raise RuntimeError("LM-head observer requires the production J26 hook first")
    out=Path(os.environ["ARM_OUT"])
    (out/("head-observer-install-"+str(os.getpid())+".json")).write_text(json.dumps(dict(
        pid=os.getpid(),production_hook_preserved=True,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())))

    @functools.wraps(original)
    def observed(self,lm_head,hidden_states,embedding_bias):
        global _calls
        control=out/"logprob-observer-control.txt"
        if not control.exists() or _calls>=2048:
            return original(self,lm_head,hidden_states,embedding_bias)
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
        if BreakableCUDAGraphCapture.current() is not None:
            raise RuntimeError("Head boundary observer must not run during recording")
        label=control.read_text().strip()
        if hidden_states.ndim!=2 or hidden_states.shape[0]>16 or hidden_states.shape[1]!=4096:
            raise RuntimeError("Head observer shape budget exceeded")
        before=hidden_states.detach().cpu().contiguous()
        result=original(self,lm_head,hidden_states,embedding_bias)
        after=hidden_states.detach().cpu().contiguous()
        projected=result.detach().cpu().contiguous()
        import torch
        rows=[]
        for index in range(before.shape[0]):
            raw=before[index].view(torch.uint8).numpy().tobytes()
            post=after[index].view(torch.uint8).numpy().tobytes()
            output=projected[index].view(torch.uint8).numpy().tobytes()
            rows.append(dict(row=index,hidden_sha256=hashlib.sha256(raw).hexdigest(),
                input_unchanged=raw==post,projection_sha256=hashlib.sha256(output).hexdigest()))
        weight=getattr(lm_head,"weight",None)
        key=(label,id(self))
        snapshots=[]
        if key not in _first and len(_first)<8:
            _first.add(key)
            stem="head-first-"+str(os.getpid())+"-"+str(len(_first))
            for suffix,tensor in (("input",before),("projection",projected)):
                with (out/(stem+"-"+suffix+".bin")).open("xb") as stream:
                    stream.write(tensor.view(torch.uint8).numpy().tobytes())
            snapshots.append(stem)
        _calls+=1
        record=dict(label=label,call=_calls,head_key=str(id(self)),weight_ptr=weight.data_ptr() if weight is not None else None,
                    weight_shape=list(weight.shape) if weight is not None else None,
                    input_shape=list(hidden_states.shape),input_dtype=str(hidden_states.dtype),
                    output_shape=list(result.shape),output_dtype=str(result.dtype),rows=rows,snapshots=snapshots)
        path=out/("head-observer-"+str(os.getpid())+".jsonl")
        if path.exists() and path.stat().st_size>32*1024*1024:
            raise RuntimeError("Head observer log budget exceeded")
        with path.open("a") as stream:
            stream.write(json.dumps(record)+"\n")
        return result

    observed._head_observer=True
    cls._apply_head=observed


def install():
    if os.environ.get("DSV4_LP_OBSERVER")!="1":
        return
    import kp_lmhead_seq
    original_patch=kp_lmhead_seq.patch_logits

    @functools.wraps(original_patch)
    def chained(module):
        original_patch(module)
        patch(module)
    # Existing production import-loader closures resolve this module-level
    # function at execution time. Do not bypass their finders with PathFinder.
    kp_lmhead_seq.patch_logits=chained
    if MODULE in sys.modules:
        chained(sys.modules[MODULE])
