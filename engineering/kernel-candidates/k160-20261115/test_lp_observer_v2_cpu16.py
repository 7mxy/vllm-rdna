"""CPU-only tests for the actual two-input GPU-runner observer signature."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types

ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("lp_observer_v2",ROOT/"lp-observer-v2-hook/lp_observer_v2.py")
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
assert module.MODULE=="vllm.v1.worker.gpu.sample.logprob"
os.environ.pop("DSV4_LP_OBSERVER",None)
before=list(sys.meta_path)
module.install()
assert sys.meta_path==before
import torch
assert not torch.cuda.is_initialized()
fake=types.ModuleType("vllm.compilation.breakable_cudagraph")
fake.BreakableCUDAGraphCapture=type("Capture",(),{"current":staticmethod(lambda:None)})
sys.modules[fake.__name__]=fake
state=dict(calls=0,perturb=False)


def compute(logits,ids):
    state["calls"]+=1
    result=logits.log_softmax(dim=-1,dtype=torch.float32).gather(-1,ids)
    return result+state["calls"]*.001 if state["perturb"] else result


target=types.SimpleNamespace(compute_token_logprobs=compute)
with tempfile.TemporaryDirectory(dir="/tmp/kilo") as directory:
    os.environ["ARM_OUT"]=directory
    module.patch(target)
    data=torch.arange(17,dtype=torch.float32).repeat(4,1)
    ids=torch.tensor([[0,3,5]]).repeat(4,1)
    expected=data.log_softmax(dim=-1).gather(-1,ids)
    assert torch.equal(target.compute_token_logprobs(data,ids),expected) and state["calls"]==1
    control=Path(directory)/"logprob-observer-control.txt"
    control.write_text("cpu-r0")
    assert torch.equal(target.compute_token_logprobs(data,ids),expected) and state["calls"]==3
    control.write_text("cpu-r1")
    assert torch.equal(target.compute_token_logprobs(data,ids),expected) and state["calls"]==5
    rows=[json.loads(line) for line in next(Path(directory).glob("lp-observer-*.jsonl")).read_text().splitlines()]
    assert all(row["paired_equal"] and not row["prior_same_input_output_differs"] for call in rows for row in call["rows"])
    state["perturb"]=True
    target.compute_token_logprobs(data,ids)
    rows=[json.loads(line) for line in next(Path(directory).glob("lp-observer-*.jsonl")).read_text().splitlines()]
    assert all(not row["paired_equal"] for row in rows[-1]["rows"])
    assert list(Path(directory).glob("lp-snapshot-*.bin"))
assert not torch.cuda.is_initialized()
with (ROOT/"TEST-LP-OBSERVER-V2-CPU-20261116.json").open("x") as stream:
    json.dump(dict(passed=True,actual_two_argument_signature=True,returns_original_exact=True,
                   detects_injected_difference=True,snapshots_bounded=True,gpu_initialised=False),stream,indent=2)
print("LP_OBSERVER_V2_CPU passed; no GPU initialisation")
