"""Replay actual HC gate tensors with original PyTorch BLAS determinism settings.

GPU0-only under the owned isolated controller. No replacement kernel, no model
load and no inference claims. Preserve every sample and the failing modes.
"""
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import psutil
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/"register-a25"
OUT=ROOT/"hc-sgemm-isolated-a26"
OUT.mkdir(exist_ok=False)
metadata=json.loads((SOURCE/"hc-tail-1873295.jsonl").read_text().splitlines()[0])
if metadata["label"]!="smoke":
    raise RuntimeError("Expected sealed smoke tensors")


def load(info,expected):
    data=(SOURCE/info["file"]).read_bytes()
    digest=hashlib.sha256(data).hexdigest()
    if digest!=info["sha256"] or digest!=expected or len(data)!=info["nbytes"]:
        raise RuntimeError("Captured input seal mismatch")
    return torch.from_numpy(np.frombuffer(data,dtype=np.float32).copy().reshape(info["shape"]))


input_cpu=load(metadata["projection"]["input"],"b6272e5805746cdcec0b3953c512e8737603548a3fd32919384e47e08abfb5ad")
weight_cpu=load(metadata["projection"]["weight"],"b71f6868fbd4d36ae4a03224ef0ee48c0e0cdf97cf64423c06e62adba32f8254")
if tuple(input_cpu.shape)!=(270,16384) or tuple(weight_cpu.shape)!=(4,16384):
    raise RuntimeError("Unexpected captured projection dimensions")
report=dict(source="register-a25/smoke",input_sha256=metadata["projection"]["input"]["sha256"],
    weight_sha256=metadata["projection"]["weight"]["sha256"],torch_version=torch.__version__,torch_git=torch.version.git_version,
    hip_version=torch.version.hip,phases=[],errors=[],production_modified=False,
    caveat="Deterministic original BLAS is a numerical-reference discriminator, not yet a qualified production change.")
old=torch.are_deterministic_algorithms_enabled()
old_warn=torch.is_deterministic_algorithms_warn_only_enabled()
try:
    torch.cuda.set_device(0)
    report["device"]=torch.cuda.get_device_name(0)
    x=input_cpu.cuda()
    w=weight_cpu.cuda()
    for _ in range(5):
        F.linear(x,w)
    torch.cuda.synchronize()
    reference=None
    for phase,enabled in (("default-before",False),("deterministic",True),("default-after",False)):
        row=dict(name=phase,deterministic=enabled,samples=[])
        try:
            torch.use_deterministic_algorithms(enabled,warn_only=False)
            for index in range(20):
                start=torch.cuda.Event(enable_timing=True)
                end=torch.cuda.Event(enable_timing=True)
                start.record()
                output=F.linear(x,w)
                end.record()
                end.synchronize()
                cpu=output.cpu().contiguous().numpy()
                data=cpu.tobytes()
                filename=phase+"-"+str(index)+".bin"
                with (OUT/filename).open("xb") as stream:
                    stream.write(data)
                if reference is None:
                    reference=cpu.copy()
                row["samples"].append(dict(index=index,sha256=hashlib.sha256(data).hexdigest(),
                    gpu_ms=start.elapsed_time(end),file=filename,
                    differing_values_from_first_default=int(np.count_nonzero(cpu.view(np.uint32)!=reference.view(np.uint32))),
                    max_abs_from_first_default=float(np.max(np.abs(cpu-reference)))))
            row["unique_outputs"]=len({item["sha256"] for item in row["samples"]})
            row["repeatable"]=row["unique_outputs"]==1
        except Exception as exc:
            row["error"]=repr(exc)
            report["errors"].append(dict(phase=phase,error=repr(exc)))
        report["phases"].append(row)
        print("HC_SGEMM_PHASE "+json.dumps({key:row.get(key) for key in ("name","deterministic","repeatable","unique_outputs","error")}),flush=True)
    maps=sorted({item.path for item in psutil.Process().memory_maps() if "rocblas" in item.path and item.path.endswith(".so")})
    report["rocblas_libraries"]=[dict(path=path,sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest()) for path in maps]
    report["peak_torch_allocated_bytes"]=torch.cuda.max_memory_allocated()
    report["peak_torch_reserved_bytes"]=torch.cuda.max_memory_reserved()
finally:
    torch.use_deterministic_algorithms(old,warn_only=old_warn)
    with (OUT/"summary.json").open("x") as stream:
        json.dump(report,stream,indent=2)
print(json.dumps(dict(errors=report["errors"],phases=[{key:item.get(key) for key in
    ("name","repeatable","unique_outputs","error")} for item in report["phases"]])),flush=True)
raise SystemExit(0 if not report["errors"] else 1)
