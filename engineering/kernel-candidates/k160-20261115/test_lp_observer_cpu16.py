"""CPU-only observer return-value, default-off and paired-hash checks."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types

ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("lp_observer",ROOT/"lp-observer-hook/lp_observer.py")
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
os.environ.pop("DSV4_LP_OBSERVER",None)
before=list(sys.meta_path)
module.install()
assert sys.meta_path==before
import torch
assert not torch.cuda.is_initialized()
fake=types.ModuleType("vllm.compilation.breakable_cudagraph")
fake.BreakableCUDAGraphCapture=type("Capture",(),{"current":staticmethod(lambda:None)})
sys.modules[fake.__name__]=fake
calls=[]


class Sampler:
    @staticmethod
    def compute_logprobs(logits):
        calls.append(1)
        return logits.log_softmax(dim=-1,dtype=torch.float32)


with tempfile.TemporaryDirectory(dir="/tmp/kilo") as directory:
    os.environ["ARM_OUT"]=directory
    module.patch(types.SimpleNamespace(Sampler=Sampler))
    data=torch.arange(17,dtype=torch.float32).repeat(4,1)
    expected=data.log_softmax(dim=-1)
    assert torch.equal(Sampler.compute_logprobs(data),expected) and len(calls)==1
    control=Path(directory)/"logprob-observer-control.txt"
    control.write_text("cpu-r0")
    assert torch.equal(Sampler.compute_logprobs(data),expected) and len(calls)==3
    control.write_text("cpu-r1")
    assert torch.equal(Sampler.compute_logprobs(data),expected) and len(calls)==5
    rows=[json.loads(x) for x in next(Path(directory).glob("lp-observer-*.jsonl")).read_text().splitlines()]
    assert len(rows)==2 and all(row["paired_equal"] and not row["prior_same_input_output_differs"] for call in rows for row in call["rows"])
    assert all(row["prior_same_input"] for row in rows[1]["rows"])
    assert not list(Path(directory).glob("*.bin"))
assert not torch.cuda.is_initialized()
with (ROOT/"TEST-LP-OBSERVER-CPU-20261116.json").open("x") as stream:
    json.dump(dict(passed=True,default_off=True,returns_original_exact=True,paired_hashes=True,gpu_initialised=False),stream,indent=2)
print("LP_OBSERVER_CPU passed; no GPU initialisation")
