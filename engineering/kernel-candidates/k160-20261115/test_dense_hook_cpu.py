"""Default-off isolation and explicit-policy sanity; no visible GPUs."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
os.environ.update(DSV4_KP_DENSE_LDS="0",HIP_VISIBLE_DEVICES="",ROCR_VISIBLE_DEVICES="",CUDA_VISIBLE_DEVICES="")
spec = importlib.util.spec_from_file_location("dense_hook_cpu",ROOT/"dense-lds-hook/dense_lds_hook.py")
hook = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hook)
hook.install()
assert "torch" not in sys.modules
policy = json.loads((ROOT/"dense-pair-policy.json").read_text())
assert all(int(key.split("x")[0]) < 32 for key in policy["selected"])
assert policy["library_sha256"] == hashlib.sha256((ROOT/"build-dense-pair-a1/kp_dense_pair_a1.so").read_bytes()).hexdigest()
with (ROOT/"TEST-dense-hook-CPU.json").open("x") as stream:
    json.dump(dict(passed=True,no_torch_import_default_off=True,selected_shapes=len(policy["selected"]),
        prefill_shapes_selected=False,mode_values=sorted(set(policy["selected"].values())),
        caveat="CPU wiring only; full-model integration not yet qualified."),stream,indent=2)
print("DENSE_HOOK_CPU passed",flush=True)
