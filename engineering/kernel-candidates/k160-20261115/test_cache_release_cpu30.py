"""CPU-only allocator-study control and live-state preservation regression."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types

ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("cache_release",ROOT/"cache-release-hook/cache_release.py")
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
state=dict(empty=0,sync=0,capture=0)


class Runner:
    def capture_model(self,*,profile_only=False):
        state["capture"]+=1
        return 73 if profile_only else 91
    def execute_model(self,*args,**kwargs):
        return "original-execution"


def fake_view(runner,pointers=False):
    row=dict(allocated_bytes=1000,reserved_bytes=2000 if not state["empty"] else 1000,
        driver_free_bytes=(30+64*state["empty"])*1024*1024,
        allocator_pools={"(0, 1)":dict(kind="graph-private",reserved_bytes=200)})
    if pointers:
        row["pointers"]=dict(parameters="stable",parameter_count=4,kv="stable-kv",kv_count=1)
    return row


original_sync=torch.cuda.synchronize
original_empty=torch.cuda.empty_cache
try:
    with tempfile.TemporaryDirectory(dir="/tmp/kilo") as directory:
        os.environ["ARM_OUT"]=directory
        module.view=fake_view
        torch.cuda.synchronize=lambda:state.update(sync=state["sync"]+1)
        torch.cuda.empty_cache=lambda:state.update(empty=state["empty"]+1)
        module.patch(types.SimpleNamespace(GPUModelRunner=Runner))
        obj=Runner()
        assert obj.capture_model(profile_only=True)==73 and state["empty"]==0
        assert obj.capture_model()==91 and state["empty"]==1 and state["sync"]==1
        assert obj.capture_model()==91 and state["empty"]==1 and state["capture"]==3
        assert obj.execute_model()=="original-execution"
        proof=json.loads(next(Path(directory).glob("cache-release-*.json")).read_text())
        assert proof["passed"] and proof["driver_free_gain_bytes"]==64*1024*1024
        assert all(proof["checks"].values())
finally:
    torch.cuda.synchronize=original_sync
    torch.cuda.empty_cache=original_empty
assert not torch.cuda.is_initialized()
with (ROOT/"TEST-CACHE-RELEASE-CPU-20261116.json").open("x") as stream:
    json.dump(dict(passed=True,default_off=True,profile_only_capture_skipped=True,once_only=True,
        original_capture_return_preserved=True,allocated_private_pools_and_pointers_checked=True,gpu_initialised=False),stream,indent=2)
print("CACHE_RELEASE_CPU passed; no GPU initialisation")
