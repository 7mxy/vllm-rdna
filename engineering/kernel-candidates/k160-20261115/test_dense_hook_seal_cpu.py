"""Exercise the exact flag-on seal validator without importing torch or opening a GPU."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
os.environ.update(DSV4_KP_DENSE_LDS="0",HIP_VISIBLE_DEVICES="",ROCR_VISIBLE_DEVICES="",CUDA_VISIBLE_DEVICES="")
spec=importlib.util.spec_from_file_location("dense_seal_test",ROOT/"dense-lds-hook/dense_lds_hook.py")
hook=importlib.util.module_from_spec(spec)
spec.loader.exec_module(hook)
hook.install()
assert "torch" not in sys.modules
os.environ["DSV4_KP_DENSE_LDS"]="1"
library,policy,policy_sha=hook.verify_configuration()
actual=hashlib.sha256(library.read_bytes()).hexdigest()
assert actual == hook.LIB_SHA == policy["library_sha256"]
correct=hook.LIB_SHA
hook.LIB_SHA="0"*64
rejected=False
try:
    hook.verify_configuration()
except RuntimeError as exc:
    assert "seal mismatch" in str(exc)
    rejected=True
finally:
    hook.LIB_SHA=correct
assert rejected and "torch" not in sys.modules
report=dict(passed=True,default_off_no_torch=True,flag_on_seal_verified_without_torch=True,
    actual_sha256=actual,policy_sha256=policy_sha,bad_static_seal_rejected=True,
    selected_shapes=len(policy["selected"]),gpu_operations=False)
with (ROOT/"TEST-dense-hook-seal-CPU-r2.json").open("x") as stream:
    json.dump(report,stream,indent=2)
print(json.dumps(report),flush=True)
