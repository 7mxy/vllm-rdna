"""CPU-only last-token selection, original-forward and bounded-row dump tests."""
import ast
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types

ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("layer_observer",ROOT/"layer-observer-hook/layer_observer.py")
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
os.environ.pop("DSV4_LP_OBSERVER",None)
before=list(sys.meta_path)
module.install()
assert sys.meta_path==before
assert module.find_row([130840,130841,130842,0],130842)==2
assert module.find_row([0,1,2,0,130842],130842) is None
import torch
assert not torch.cuda.is_initialized()
fake=types.ModuleType("vllm.compilation.breakable_cudagraph")
fake.BreakableCUDAGraphCapture=type("Capture",(),{"current":staticmethod(lambda:None)})
sys.modules[fake.__name__]=fake
counts=dict(forward=0,stage=0)


class DeepseekV4DecoderLayer:
    layer_idx=0
    def _dump_debug_stage(self,name,value):
        counts["stage"]+=1
    def forward(self,x,positions,input_ids=None):
        counts["forward"]+=1
        self._dump_debug_stage("layer_input_hidden",x)
        result=x+1
        self._dump_debug_stage("layer_output",result)
        return result


with tempfile.TemporaryDirectory(dir="/tmp/kilo") as directory:
    os.environ["ARM_OUT"]=directory
    module.patch(types.SimpleNamespace(DeepseekV4DecoderLayer=DeepseekV4DecoderLayer))
    obj=DeepseekV4DecoderLayer()
    value=torch.ones((3,4,4096),dtype=torch.bfloat16)
    positions=torch.tensor([130840,130841,130842])
    control=Path(directory)/"logprob-observer-control.txt"
    control.write_text("focus-r0")
    assert torch.equal(obj.forward(value,torch.tensor([0,1,2])),value+1)
    assert module._state["records"]==0
    assert torch.equal(obj.forward(value,positions),value+1)
    assert module._state["records"]==2
    assert torch.equal(obj.forward(value,positions),value+1)
    assert module._state["records"]==2
    control.write_text("focus-r1")
    assert torch.equal(obj.forward(value,positions),value+1)
    assert module._state["records"]==4 and counts==dict(forward=4,stage=8)
    records=[json.loads(line) for line in next(Path(directory).glob("layer-observer-*.jsonl")).read_text().splitlines()]
    assert records[0]["sha256"]==records[2]["sha256"]
    assert records[1]["sha256"]==records[3]["sha256"]
    assert all(record["row"]==2 and record["nbytes"]==32768 for record in records)
    assert not any(isinstance(value,torch.Tensor) for value in module._state.values())
    assert next(Path(directory).glob("layer-observer-*.bin")).stat().st_size==131072
assert not torch.cuda.is_initialized()
for name in ("observed_layer_request16.py","layer_observer_window16.py","observer_smoke_layer16.py"):
    ast.parse((ROOT/name).read_text())
with (ROOT/"TEST-LAYER-OBSERVER-CPU-20261116.json").open("x") as stream:
    json.dump(dict(passed=True,original_forward_exact=True,last_real_position_selected=True,
                   completed_label_not_repeated=True,row_only_copy=True,no_tensor_retention=True,gpu_initialised=False),stream,indent=2)
print("LAYER_OBSERVER_CPU passed; no GPU initialisation")
