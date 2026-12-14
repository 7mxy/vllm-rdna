"""Positive/negative static seal and default-off checks with no GPU execution."""
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
os.environ.update(DSV4_KP_DENSE_2D="0",HIP_VISIBLE_DEVICES="",ROCR_VISIBLE_DEVICES="",CUDA_VISIBLE_DEVICES="")
spec=importlib.util.spec_from_file_location("large_dense_cpu",ROOT/"dense-2d-hook/dense_2d_hook.py")
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.install()
assert "torch" not in sys.modules
library,policy,policy_sha=module.verify_configuration()
correct=module.LIB_SHA
module.LIB_SHA="0"*64
rejected=False
try: module.verify_configuration()
except RuntimeError: rejected=True
finally: module.LIB_SHA=correct
assert rejected and "torch" not in sys.modules
assert all(int(key.split("x")[0])>=32 for key in policy["selected"])
with (ROOT/"TEST-large-dense-CPU.json").open("x") as stream:
    json.dump(dict(passed=True,default_off_no_torch=True,flag_on_seal_verified=True,bad_seal_rejected=True,
        library_sha256=correct,policy_sha256=policy_sha,selected_shapes=len(policy["selected"]),gpu_operations=False),stream,indent=2)
print("LARGE_DENSE_CPU passed",flush=True)
