"""Default-off register candidate layered over the unchanged J28 admission rules."""
import functools
import hashlib
import importlib.util
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "_k160_sealed_stagger_hook", str(ROOT.parent / "prod-j28/kp_mm_stagger_hook.py")
)
sealed = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sealed)


def install():
    sealed.install()
    if os.environ.get("DSV4_KP_MM_REGISTER") != "1":
        return
    import torch
    if getattr(torch.mm, "_kp_mm_register", False):
        return
    if not getattr(torch.mm, "_kp_mm_stagger", False):
        raise RuntimeError("Register candidate requires sealed stagger integration")
    library = ROOT / "build-register-a1/kp_mm_register_a1.so"
    expected = "d6007b8a60f384e7fcd08a03f23a0d7e401b485fd466844a018bf46ca1bbc1d0"
    if hashlib.sha256(library.read_bytes()).hexdigest() != expected:
        raise RuntimeError("Register candidate library seal changed")
    torch.ops.load_library(str(library))
    original = torch.mm
    max_m = int(os.environ.get("DSV4_KP_MM_MAX_M", "4"))
    limit = int(os.environ.get("DSV4_KP_MM_SELFCHECK", "3"))
    rows16 = os.environ.get("DSV4_KP_MM_POLICY") == "rows16"
    state = dict(calls=0, checked=0, mismatches=0, capture_calls=0, shapes={})
    checks = {}

    def marker():
        destination = os.environ.get("ARM_OUT")
        if destination:
            with (Path(destination) / f"register-mm-{os.getpid()}.json").open("w") as stream:
                json.dump(dict(library=str(library), sha256=expected, **state), stream)

    @functools.wraps(original)
    def mm(input, mat2, *, out_dtype=None, out=None):
        if (not sealed._eligible(torch, input, mat2, out_dtype, out, max_m)
                or (rows16 and input.shape[0] > 12 and mat2.shape[1] == 2048)):
            kwargs = {}
            if out_dtype is not None:
                kwargs["out_dtype"] = out_dtype
            if out is not None:
                kwargs["out"] = out
            return original(input, mat2, **kwargs)
        output = torch.ops.kp_mm_register.mm(input, mat2.t())
        key = f"{input.shape[0]}x4096x{mat2.shape[1]}"
        state["calls"] += 1
        state["shapes"][key] = state["shapes"].get(key, 0) + 1
        if sealed._capturing(torch):
            state["capture_calls"] += 1
        elif checks.get(key, 0) < limit:
            reference = original(input, mat2, out_dtype=out_dtype)
            checks[key] = checks.get(key, 0) + 1
            state["checked"] += 1
            if not torch.equal(output.view(torch.int32), reference.view(torch.int32)):
                state["mismatches"] += 1
                marker()
                raise RuntimeError("Register candidate bit mismatch: " + key)
        if state["calls"] in (1, 10, 100, 1000) or state["calls"] % 20000 == 0:
            marker()
        return output

    mm._kp_mm_register = True
    torch.mm = mm
    marker()
