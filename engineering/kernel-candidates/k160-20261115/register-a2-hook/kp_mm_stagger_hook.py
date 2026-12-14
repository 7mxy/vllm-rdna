"""Default-off register A2: preserve sealed guards and fall back on unaligned views."""
import functools
import hashlib
import importlib.util
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "_k160_sealed_stagger_hook_a2", str(ROOT.parent / "prod-j28/kp_mm_stagger_hook.py")
)
sealed = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sealed)
_state = dict(calls=0, checked=0, mismatches=0, capture_calls=0, alignment_fallbacks=0, shapes={})


def aligned16(a, b):
    return ((a.data_ptr() | b.data_ptr()) & 15) == 0


def install():
    sealed.install()
    if os.environ.get("DSV4_KP_MM_REGISTER") != "1":
        return
    import torch
    if getattr(torch.mm, "_kp_mm_register_a2", False):
        return
    if not getattr(torch.mm, "_kp_mm_stagger", False):
        raise RuntimeError("Register A2 requires sealed stagger integration")
    library = ROOT / "build-register-a2/kp_mm_register_a2.so"
    expected = "65c395b1b4b11950f41cd74331549174692f3b6c9e7750a4f08a792c52a1d289"
    if hashlib.sha256(library.read_bytes()).hexdigest() != expected:
        raise RuntimeError("Register A2 library seal changed")
    torch.ops.load_library(str(library))
    original = torch.mm
    max_m = int(os.environ.get("DSV4_KP_MM_MAX_M", "4"))
    limit = int(os.environ.get("DSV4_KP_MM_SELFCHECK", "3"))
    rows16 = os.environ.get("DSV4_KP_MM_POLICY") == "rows16"
    checks = {}

    def marker():
        destination = os.environ.get("ARM_OUT")
        if destination:
            with (Path(destination) / f"register-mm-{os.getpid()}.json").open("w") as stream:
                json.dump(dict(library=str(library), sha256=expected, **_state), stream)

    @functools.wraps(original)
    def mm(input, mat2, *, out_dtype=None, out=None):
        eligible = sealed._eligible(torch, input, mat2, out_dtype, out, max_m)
        eligible = eligible and not (rows16 and input.shape[0] > 12 and mat2.shape[1] == 2048)
        if eligible and not aligned16(input, mat2):
            _state["alignment_fallbacks"] += 1
            eligible = False
        if not eligible:
            kwargs = {}
            if out_dtype is not None:
                kwargs["out_dtype"] = out_dtype
            if out is not None:
                kwargs["out"] = out
            return original(input, mat2, **kwargs)
        output = torch.ops.kp_mm_register.mm(input, mat2.t())
        key = f"{input.shape[0]}x4096x{mat2.shape[1]}"
        _state["calls"] += 1
        _state["shapes"][key] = _state["shapes"].get(key, 0) + 1
        if sealed._capturing(torch):
            _state["capture_calls"] += 1
        elif checks.get(key, 0) < limit:
            reference = original(input, mat2, out_dtype=out_dtype)
            checks[key] = checks.get(key, 0) + 1
            _state["checked"] += 1
            if not torch.equal(output.view(torch.int32), reference.view(torch.int32)):
                _state["mismatches"] += 1
                marker()
                raise RuntimeError("Register A2 bit mismatch: " + key)
        if _state["calls"] in (1, 10, 100, 1000) or _state["calls"] % 20000 == 0:
            marker()
        return output

    mm._kp_mm_register_a2 = True
    torch.mm = mm
    marker()
