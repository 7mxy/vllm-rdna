"""CPU flag-scope/exception regression; not a numerical GPU qualification."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types

ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("hc_head_deterministic",ROOT/"hc-head-deterministic-hook/hc_head_deterministic.py")
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
os.environ.pop(module.FLAG,None)
before=list(sys.meta_path)
module.install()
assert sys.meta_path==before
import torch
assert not torch.cuda.is_initialized()
capture=types.ModuleType("vllm.compilation.breakable_cudagraph")
capture.BreakableCUDAGraphCapture=type("Capture",(),{"current":staticmethod(lambda:None)})
sys.modules[capture.__name__]=capture
state=dict(fail=False,calls=0)


def original(x,fn,scale,base,out,eps,hceps):
    assert torch.are_deterministic_algorithms_enabled()
    state["calls"]+=1
    if state["fail"]:
        raise ValueError("injected original failure")
    out.copy_(x[:,0,:])
    return "original-return"


old=torch.are_deterministic_algorithms_enabled()
old_warn=torch.is_deterministic_algorithms_warn_only_enabled()
try:
    with tempfile.TemporaryDirectory(dir="/tmp/kilo") as directory:
        os.environ["ARM_OUT"]=directory
        target=types.SimpleNamespace(hc_head_reduce_triton_kernel=original)
        module.patch(target)
        x=torch.ones(2,4,4096,dtype=torch.bfloat16)
        fn=torch.zeros(4,16384)
        out=torch.empty(2,4096,dtype=torch.bfloat16)
        args=(x,fn,torch.ones(1),torch.zeros(4),out,1e-6,1e-6)
        torch.use_deterministic_algorithms(False,warn_only=False)
        assert target.hc_head_reduce_triton_kernel(*args)=="original-return"
        assert torch.equal(out,x[:,0,:]) and not torch.are_deterministic_algorithms_enabled()
        state["fail"]=True
        try:
            target.hc_head_reduce_triton_kernel(*args)
        except ValueError as exc:
            assert str(exc)=="injected original failure"
        else:
            raise AssertionError("Original exception swallowed")
        assert not torch.are_deterministic_algorithms_enabled()
        state["fail"]=False
        torch.use_deterministic_algorithms(True,warn_only=True)
        target.hc_head_reduce_triton_kernel(*args)
        assert torch.are_deterministic_algorithms_enabled() and torch.is_deterministic_algorithms_warn_only_enabled()
        assert module._state["calls"]==module._state["flag_restored"]==3
        assert state["calls"]==3
finally:
    torch.use_deterministic_algorithms(old,warn_only=old_warn)
assert not torch.cuda.is_initialized()
with (ROOT/"TEST-HC-HEAD-DETERMINISTIC-CPU-20261116.json").open("x") as stream:
    json.dump(dict(passed=True,default_off=True,original_called_once=True,flags_restored_on_error=True,
                   caller_warn_flag_preserved=True,gpu_initialised=False,numerical_qualification=False),stream,indent=2)
print("HC_HEAD_DETERMINISM_CPU passed; no GPU initialisation")
