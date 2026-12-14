"""Default-off and contiguous-offset admission proof without visible GPUs."""
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
os.environ.update(DSV4_KP_MM_STAGGER="0", DSV4_KP_MM_REGISTER="0",
                  HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="")
spec = importlib.util.spec_from_file_location("a2_cpu", ROOT / "register-a2-hook/kp_mm_stagger_hook.py")
hook = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hook)
hook.install()
assert "torch" not in sys.modules
import torch

base = torch.arange(8192+8, dtype=torch.float32).bfloat16()
weight = torch.empty((64, 4096), dtype=torch.bfloat16)
rows = []
for offset in range(9):
    value = base[offset:offset+8192].view(2, 4096)
    assert value.is_contiguous()
    aligned = hook.aligned16(value, weight)
    assert aligned == ((value.data_ptr() | weight.data_ptr()) % 16 == 0)
    rows.append(dict(storage_offset=offset, contiguous=True, pointer_mod16=value.data_ptr()%16,
                     admitted_alignment=aligned))
report = dict(default_off_imports_no_torch=True, cpu_only=True, offsets=rows,
              observation="Contiguity alone does not imply uint4 alignment; zero and8-BF16 offsets align,1..7 do not.")
with (ROOT / "TEST-register-a2-CPU.json").open("x") as stream:
    json.dump(report, stream, indent=2)
print(json.dumps(report), flush=True)
