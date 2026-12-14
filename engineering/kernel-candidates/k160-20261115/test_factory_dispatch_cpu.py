"""Confirm no-tensor CompositeExplicitAutograd dispatch without touching a GPU."""
import json
import os
from pathlib import Path

os.environ.update(HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="")
import torch

library = torch.library.Library("k160_factory_dispatch_probe", "DEF")
library.define("make(bool value) -> Tensor")
library.impl("make", lambda value:torch.tensor([float(value)], device="cpu"), "CompositeExplicitAutograd")
result = torch.ops.k160_factory_dispatch_probe.make(True)
assert result.item() == 1 and result.device.type == "cpu" and not torch.cuda.is_initialized()
report = dict(passed=True,dispatcher="CompositeExplicitAutograd",no_tensor_arguments=True,
    cuda_initialized=False,scope="Dispatch plumbing only; does not validate the GPU decoder or GEMM.")
with (Path(__file__).resolve().parent/"TEST-dense-factory-dispatch-CPU.json").open("x") as stream:
    json.dump(report,stream,indent=2)
print(json.dumps(report),flush=True)
