"""CPU-only proof: paired SGEMM checks do not replace consumed gate results."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types

ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("tail_observer",ROOT/"tail-observer-hook/tail_observer.py")
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
os.environ.pop("DSV4_LP_OBSERVER",None)
before=list(sys.meta_path)
module.install()
assert sys.meta_path==before
import torch
import torch.nn.functional as F
assert not torch.cuda.is_initialized()
scope=types.ModuleType("layer_observer_v3")
scope.impl=types.SimpleNamespace(_state=dict(active=True,label="cpu-r0",row=2))
sys.modules[scope.__name__]=scope
capture=types.ModuleType("vllm.compilation.breakable_cudagraph")
capture.BreakableCUDAGraphCapture=type("Capture",(),{"current":staticmethod(lambda:None)})
sys.modules[capture.__name__]=capture


def hc(x,fn,scale,base,out,norm_eps,hc_eps):
    flat=x.flatten(-2)
    normed=(flat.float()*torch.rsqrt(flat.float().square().mean(-1,keepdim=True)+norm_eps)).to(x.dtype)
    mixes=F.linear(normed.float(),fn)
    gates=torch.sigmoid(mixes*scale+base)+hc_eps
    out.copy_((gates.unsqueeze(-1)*x.float()).sum(1).to(x.dtype))


class Norm:
    weight=torch.ones(4096)
    def forward(self,x):
        return x*2


torch.manual_seed(17)
x=torch.randn(3,4,4096).to(torch.bfloat16)
fn=torch.randn(4,16384)*.001
scale=torch.ones(1)
base=torch.zeros(4)
expected=torch.empty(3,4096,dtype=torch.bfloat16)
hc(x,fn,scale,base,expected,1e-6,1e-6)
target=types.SimpleNamespace(hc_head_reduce_triton_kernel=hc)
with tempfile.TemporaryDirectory(dir="/tmp/kilo") as directory:
    os.environ["ARM_OUT"]=directory
    module.patch_hc(target)
    module.patch_norm(types.SimpleNamespace(RMSNorm=Norm))
    out=torch.empty_like(expected)
    original_linear=F.linear
    assert target.hc_head_reduce_triton_kernel(x,fn,scale,base,out,1e-6,1e-6) is None
    assert torch.equal(out,expected) and F.linear is original_linear
    assert torch.equal(Norm().forward(out),out*2) and module._ready is None
    state=dict(calls=0)
    def changing(input,weight,bias=None):
        state["calls"]+=1
        return original_linear(input,weight,bias)+state["calls"]*.001
    F.linear=changing
    scope.impl._state["label"]="cpu-r1"
    try:
        target.hc_head_reduce_triton_kernel(x,fn,scale,base,out,1e-6,1e-6)
        assert F.linear is changing and state["calls"]==3
    finally:
        F.linear=original_linear
    records=[json.loads(line) for line in next(Path(directory).glob("hc-tail-[0-9]*.jsonl")).read_text().splitlines()]
    assert records[0]["projection"]["paired_exact"] and not records[1]["projection"]["paired_exact"]
    first_file=records[1]["projection"]["outputs"][0]["file"]
    import numpy as np
    first=torch.from_numpy(np.frombuffer((Path(directory)/first_file).read_bytes(),dtype=np.float32).copy()).reshape(3,4)
    gates=torch.sigmoid(first*scale+base)+1e-6
    expected_first=(gates.unsqueeze(-1)*x.float()).sum(1).to(x.dtype)
    assert torch.equal(out,expected_first)
    Norm().forward(out)
    assert module._ready is None
    assert all(record["hidden_input_unchanged"] and record["projection"]["input_unchanged"] for record in records)
assert not torch.cuda.is_initialized()
with (ROOT/"TEST-TAIL-OBSERVER-CPU-20261116.json").open("x") as stream:
    json.dump(dict(passed=True,returns_first_original=True,paired_difference_detected=True,
                   global_linear_restored=True,norm_original_exact=True,gpu_initialised=False),stream,indent=2)
print("TAIL_OBSERVER_CPU passed; original gate consumed, no GPU initialisation")
