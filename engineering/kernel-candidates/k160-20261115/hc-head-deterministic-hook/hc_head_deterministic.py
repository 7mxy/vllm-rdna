"""Default-off diagnostic of deterministic ORIGINAL BLAS in HC-head only.

This selects a stable native reduction order, not an approved production
reference or a bit-identical substitute for every old nondeterministic output.
No custom GEMM, quantization change, tensor substitution or global sticky flag.
"""
import functools
import hashlib
import importlib.abc
import json
import os
from pathlib import Path
import sys
import threading

FLAG="DSV4_HC_HEAD_DETERMINISTIC"
MODULE="vllm.model_executor.kernels.mhc.triton"
_lock=threading.RLock()
_state=dict(installed=False,calls=0,flag_restored=0,errors=0,recording_calls=0)


def marker():
    if _state["calls"] in (0,1,10,100,1000) or _state["errors"]:
        path=Path(os.environ["ARM_OUT"])/("hc-head-deterministic-"+str(os.getpid())+".json")
        path.write_text(json.dumps(dict(**_state,flag=FLAG,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            numerical_status="EXPERIMENTAL native deterministic order; production reference change not approved")))


def patch(module):
    original=module.hc_head_reduce_triton_kernel
    if getattr(original,"_hc_head_deterministic",False):
        return

    @functools.wraps(original)
    def observed(x,hc_fn,hc_scale,hc_base,out,norm_eps,hc_eps):
        import torch
        if x.ndim!=3 or tuple(x.shape[1:])!=(4,4096) or hc_fn.dtype!=torch.float32 or tuple(hc_fn.shape)!=(4,16384):
            raise RuntimeError("Unqualified deterministic HC-head shape/dtype")
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
        if BreakableCUDAGraphCapture.current() is not None:
            _state["recording_calls"]+=1
        with _lock:
            enabled=torch.are_deterministic_algorithms_enabled()
            warn=torch.is_deterministic_algorithms_warn_only_enabled()
            _state["calls"]+=1
            if not enabled:
                torch.use_deterministic_algorithms(True,warn_only=False)
            try:
                return original(x,hc_fn,hc_scale,hc_base,out,norm_eps,hc_eps)
            except Exception:
                _state["errors"]+=1
                raise
            finally:
                if not enabled:
                    torch.use_deterministic_algorithms(enabled,warn_only=warn)
                restored=torch.are_deterministic_algorithms_enabled()==enabled and torch.is_deterministic_algorithms_warn_only_enabled()==warn
                _state["flag_restored"]+=int(restored)
                if not restored:
                    _state["errors"]+=1
                    raise RuntimeError("Failed to restore caller determinism flags")
                marker()
    observed._hc_head_deterministic=True
    module.hc_head_reduce_triton_kernel=observed
    _state["installed"]=True
    marker()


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
