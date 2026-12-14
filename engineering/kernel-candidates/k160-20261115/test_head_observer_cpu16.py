"""CPU-only proof of original head preservation and bounded tensor-free metadata."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types

ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("head_observer",ROOT/"lp-observer-v3-hook/head_observer.py")
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
os.environ.pop("DSV4_LP_OBSERVER",None)
module.install()
import torch
assert not torch.cuda.is_initialized()
fake=types.ModuleType("vllm.compilation.breakable_cudagraph")
fake.BreakableCUDAGraphCapture=type("Capture",(),{"current":staticmethod(lambda:None)})
sys.modules[fake.__name__]=fake
calls=[]


class LogitsProcessor:
    def _apply_head(self,head,hidden,bias):
        calls.append(1)
        return hidden@head.weight.T
    _apply_head._kp_lmhead_seq=True


with tempfile.TemporaryDirectory(dir="/tmp/kilo") as directory:
    os.environ["ARM_OUT"]=directory
    module.patch(types.SimpleNamespace(LogitsProcessor=LogitsProcessor))
    obj=LogitsProcessor()
    head=types.SimpleNamespace(weight=torch.arange(16384,dtype=torch.float32).reshape(4,4096)/16384)
    hidden=torch.arange(8192,dtype=torch.float32).reshape(2,4096)/8192
    expected=hidden@head.weight.T
    assert torch.equal(obj._apply_head(head,hidden,None),expected) and len(calls)==1
    control=Path(directory)/"logprob-observer-control.txt"
    control.write_text("cpu-r0")
    assert torch.equal(obj._apply_head(head,hidden,None),expected) and len(calls)==2
    control.write_text("cpu-r1")
    assert torch.equal(obj._apply_head(head,hidden,None),expected) and len(calls)==3
    rows=[json.loads(line) for line in next(Path(directory).glob("head-observer-*.jsonl")).read_text().splitlines()]
    assert len(rows)==2 and rows[0]["rows"]==rows[1]["rows"]
    assert all(row["input_unchanged"] for call in rows for row in call["rows"])
    assert getattr(LogitsProcessor._apply_head,"_kp_lmhead_seq")
    assert all(not isinstance(value,torch.Tensor) for value in module._first)
assert not torch.cuda.is_initialized()
with (ROOT/"TEST-HEAD-OBSERVER-CPU-20261116.json").open("x") as stream:
    json.dump(dict(passed=True,returns_original_exact=True,production_hook_preserved=True,
                   no_extra_head_call=True,default_off=True,gpu_initialised=False),stream,indent=2)
print("HEAD_OBSERVER_CPU passed; no GPU initialisation")
