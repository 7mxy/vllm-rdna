"""Native-plugin worker integration before model construction; no frozen-tree edit."""
import functools
import importlib.abc
import json
import os
import sys
from .config import RELEASE_ID,proof_directory,live_flags

MODULE="vllm.v1.worker.gpu.model_runner"


def configuration_proof(runner,phase):
    import torch
    flags=live_flags()
    if flags["DSV4_K160_DENSE2D"]!="1" or flags["DSV4_KP_MM_REGISTER"]!="1":
        raise RuntimeError("Integrated K160 extension requires explicit dense2D and qualified J36 register flags")
    forbidden=("DSV4_KP_DENSE_2D","DSV4_HC_HEAD_DETERMINISTIC","DSV4_KP_POST_CAPTURE_EMPTY_CACHE",
               "DSV4_KP_PROFILE16","DSV4_KP_LEDGER16","DSV4_KP_CENSUS16","DSV4_LP_OBSERVER")
    if any(flags[name]!="0" for name in forbidden):
        raise RuntimeError("Integrated release contains missing or enabled benchmark/numerical experiment flags")
    if torch.are_deterministic_algorithms_enabled():
        raise RuntimeError("Integrated K160 candidate must preserve original native HC-head reference")
    config=runner.vllm_config
    parallel=config.parallel_config
    scheduler=config.scheduler_config
    spec=config.speculative_config
    details=dict(tp=parallel.tensor_parallel_size,max_model_len=config.model_config.max_model_len,
        max_num_seqs=scheduler.max_num_seqs,max_num_batched_tokens=scheduler.max_num_batched_tokens,
        speculative_tokens=getattr(spec,"num_speculative_tokens",None),
        kv_cache_memory_bytes=getattr(config.cache_config,"kv_cache_memory_bytes",None))
    if (details["tp"],details["max_model_len"],details["max_num_seqs"],details["max_num_batched_tokens"],details["speculative_tokens"])!=(4,204800,4,512,3):
        raise RuntimeError("Integrated K160 production settings mismatch: "+repr(details))
    record=dict(release_id=RELEASE_ID,phase=phase,pid=os.getpid(),runtime_flags=flags,configuration=details,
        deterministic_algorithms=False,float32_matmul_precision=torch.get_float32_matmul_precision(),loader="vllm.general_plugins")
    (proof_directory()/("k160-runtime-"+str(os.getpid())+"-"+phase+".json")).write_text(json.dumps(record,indent=2))


def patch(module):
    cls=module.GPUModelRunner
    original=cls.load_model
    if getattr(original,"_dsv4_k160_release",None)==RELEASE_ID:
        return

    @functools.wraps(original)
    def load_model(self,*args,**kwargs):
        from . import dispatcher
        dispatcher.install()
        configuration_proof(self,"before-model-load")
        result=original(self,*args,**kwargs)
        dispatcher.require_installed()
        configuration_proof(self,"after-model-load")
        return result
    load_model._dsv4_k160_release=RELEASE_ID
    cls.load_model=load_model
    original_capture=cls.capture_model

    @functools.wraps(original_capture)
    def capture_model(self,*args,**kwargs):
        result=original_capture(self,*args,**kwargs)
        if not kwargs.get("profile_only",False):
            from . import dispatcher
            dispatcher.require_installed()
            configuration_proof(self,"after-capture")
            dispatcher.marker()
        return result
    cls.capture_model=capture_model


def install():
    previous=tuple(sys.meta_path)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,fullname,path=None,target=None):
            if fullname!=MODULE:
                return None
            for finder in previous:
                if finder is self:
                    continue
                method=getattr(finder,"find_spec",None)
                spec=method(fullname,path,target) if method else None
                if spec is None:
                    continue
                loader=spec.loader
                if loader is None:
                    return spec
                class Loader(importlib.abc.Loader):
                    def create_module(self,spec):
                        return loader.create_module(spec) if hasattr(loader,"create_module") else None
                    def exec_module(self,module):
                        loader.exec_module(module)
                        patch(module)
                    def __getattr__(self,name):
                        return getattr(loader,name)
                spec.loader=Loader()
                return spec
            return None
    if not any(getattr(finder,"__k160_release__",None)==RELEASE_ID for finder in previous):
        finder=Finder()
        finder.__k160_release__=RELEASE_ID
        sys.meta_path.insert(0,finder)
    module=sys.modules.get(MODULE)
    if module is not None and hasattr(module,"GPUModelRunner"):
        patch(module)
