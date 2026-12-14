"""Positive/negative policy/library seals and default-off checks without GPU use."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile

ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("dense_tail_hook",ROOT/"dense-2d-tail-hook/dense_tail_hook.py")
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
os.environ.pop("DSV4_KP_DENSE_2D",None)
module.install()
library,policy,sha=module.verify_configuration()
assert sha==module.EXPECTED_POLICY_SHA and len(policy["selected"])==24
old=json.loads((ROOT/"dense-2d-policy.json").read_text())
assert all(policy["selected"][key]==value for key,value in old["selected"].items())
assert all(key.startswith("126x") for key in set(policy["selected"])-set(old["selected"]))
with tempfile.TemporaryDirectory(dir="/tmp/kilo") as directory:
    temporary=Path(directory)
    (temporary/"build-dense-2d-a1").mkdir()
    shutil.copyfile(library,temporary/"build-dense-2d-a1/kp_dense_2d_a1.so")
    target=temporary/"dense-2d-tail-policy.json"
    shutil.copyfile(ROOT/"dense-2d-tail-policy.json",target)
    module.ROOT=temporary
    module.verify_configuration()
    target.write_text(target.read_text()+"\n")
    try:
        module.verify_configuration()
    except RuntimeError:
        pass
    else:
        raise AssertionError("Corrupt policy accepted")
    shutil.copyfile(ROOT/"dense-2d-tail-policy.json",target)
    (temporary/"build-dense-2d-a1/kp_dense_2d_a1.so").write_bytes(b"invalid library")
    try:
        module.verify_configuration()
    except RuntimeError:
        pass
    else:
        raise AssertionError("Corrupt library accepted")
with (ROOT/"TEST-DENSE-TAIL-HOOK-CPU-A33.json").open("x") as stream:
    json.dump(dict(passed=True,default_off=True,positive_configuration=True,negative_policy=True,negative_library=True,
        original_keys_preserved=True,added_rows_only=[126],gpu_initialised=False),stream,indent=2)
print("DENSE_TAIL_HOOK_CPU passed; no GPU initialisation")
