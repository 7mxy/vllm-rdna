"""Hash raw logits and paired log-softmax results; always return original result.

No tensor references survive a call. CPU hashes span the complete vocabulary,
not just top-k. This observer is diagnostic and its throughput is not a benchmark.
"""
import functools
import hashlib
import importlib.abc
import importlib.machinery
import json
import os
from pathlib import Path
import sys

MODULE="vllm.v1.sample.sampler"
_calls=0
_seen={}
_snapshots=0


def patch(module):
    cls=module.Sampler
    original=cls.compute_logprobs
    if getattr(original,"_lp_observer",False):
        return
    out=Path(os.environ["ARM_OUT"])
    (out/("lp-observer-install-"+str(os.getpid())+".json")).write_text(json.dumps(dict(
        pid=os.getpid(), installed=True, returns_original=True, max_calls=1024,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())))

    @functools.wraps(original)
    def observed(logits):
        global _calls,_snapshots
        result=original(logits)
        control=out/"logprob-observer-control.txt"
        if not control.exists() or _calls>=1024:
            return result
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
        if BreakableCUDAGraphCapture.current() is not None:
            raise RuntimeError("Logprob observer must not run during recording")
        if logits.ndim!=2 or logits.shape[0]>16 or logits.shape[1]>262144:
            raise RuntimeError("Observer shape budget exceeded")
        label=control.read_text().strip()
        if not label or len(label)>80:
            raise RuntimeError("Invalid observer label")
        _calls+=1
        # Calling the same pure FP32 log-softmax twice does not replace either
        # model arithmetic or the result consumed by the sampler.
        repeat=original(logits)
        raw_cpu=logits.detach().cpu().contiguous()
        result_cpu=result.detach().cpu().contiguous()
        repeat_cpu=repeat.detach().cpu().contiguous()
        rows=[]
        import torch
        for index in range(logits.shape[0]):
            raw=raw_cpu[index].view(torch.uint8).numpy().tobytes()
            first=result_cpu[index].view(torch.uint8).numpy().tobytes()
            second=repeat_cpu[index].view(torch.uint8).numpy().tobytes()
            key=hashlib.sha256(raw).hexdigest()
            first_sha=hashlib.sha256(first).hexdigest()
            second_sha=hashlib.sha256(second).hexdigest()
            prior=_seen.get(key)
            changed=prior is not None and prior["output_sha256"]!=first_sha
            item=dict(row=index,input_sha256=key,output_sha256=first_sha,repeat_sha256=second_sha,
                      paired_equal=first_sha==second_sha,prior_same_input=prior,
                      prior_same_input_output_differs=changed)
            if (changed or first_sha!=second_sha) and _snapshots<8:
                stem="lp-snapshot-"+str(os.getpid())+"-"+str(_snapshots)
                for suffix,data in (("input",raw),("first",first),("repeat",second)):
                    with (out/(stem+"-"+suffix+".bin")).open("xb") as stream:
                        stream.write(data)
                item["snapshot_stem"]=stem
                _snapshots+=1
            _seen[key]=dict(label=label,call=_calls,row=index,output_sha256=first_sha)
            rows.append(item)
        path=out/("lp-observer-"+str(os.getpid())+".jsonl")
        if path.exists() and path.stat().st_size>32*1024*1024:
            raise RuntimeError("Observer output budget exceeded")
        with path.open("a") as stream:
            stream.write(json.dumps(dict(label=label,call=_calls,shape=list(logits.shape),
                stride=list(logits.stride()),dtype=str(logits.dtype),rows=rows))+"\n")
        return result
    observed._lp_observer=True
    cls.compute_logprobs=staticmethod(observed)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname!=MODULE:
            return None
        spec=importlib.machinery.PathFinder.find_spec(fullname,path)
        if spec is None or spec.loader is None:
            return None
        loader=spec.loader
        class Loader(importlib.abc.Loader):
            def create_module(self,spec):
                return loader.create_module(spec) if hasattr(loader,"create_module") else None
            def exec_module(self,module):
                loader.exec_module(module)
                patch(module)
        spec.loader=Loader()
        return spec


def install():
    if os.environ.get("DSV4_LP_OBSERVER")!="1":
        return
    if MODULE in sys.modules:
        patch(sys.modules[MODULE])
    else:
        sys.meta_path.insert(0,Finder())
