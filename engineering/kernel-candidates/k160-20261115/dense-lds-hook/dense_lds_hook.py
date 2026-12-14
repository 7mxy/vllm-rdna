"""Measured-shape-only, default-off FP32 LDS dispatch; preserve all existing fallback paths."""
import functools
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIB_SHA = "f60d4f0a55a0ba6ef8898c2a8992652adb2bcd3274f1d84836b03cc13a8e7a1f"
STATE = dict(calls=0,selected=0,checked=0,checked_rows=0,mismatches=0,capture_selected=0,
             counts={},capture_counts={},selected_counts={})


def verify_configuration():
    """CPU-only flag-on seal validation, directly testable before a GPU window."""
    library = ROOT / "build-dense-pair-a1/kp_dense_pair_a1.so"
    policy_path = ROOT / "dense-pair-policy.json"
    policy = json.loads(policy_path.read_text())
    if hashlib.sha256(library.read_bytes()).hexdigest() != LIB_SHA or policy["library_sha256"] != LIB_SHA:
        raise RuntimeError("Dense candidate library seal mismatch")
    policy_sha = hashlib.sha256(policy_path.read_bytes()).hexdigest()
    return library,policy,policy_sha


def install():
    if os.environ.get("DSV4_KP_DENSE_LDS") != "1":
        return
    library,policy,policy_sha = verify_configuration()
    import torch
    from torch._subclasses.fake_tensor import FakeTensor
    from vllm import _custom_ops as ops
    if getattr(ops.gemm_w8a16_fp8_dense,"_kp_dense_lds",False):
        return
    torch.ops.load_library(str(library))
    original = ops.gemm_w8a16_fp8_dense
    check_limit = int(os.environ.get("DSV4_KP_DENSE_LDS_SELFCHECK","3"))
    checked = {}

    def marker():
        destination = os.environ.get("ARM_OUT")
        if destination:
            with (Path(destination)/f"dense-lds-{os.getpid()}.json").open("w") as stream:
                json.dump(dict(library=str(library),sha256=LIB_SHA,policy_sha256=policy_sha,**STATE),stream)

    @functools.wraps(original)
    def gemm(a,b,scales,out,gs):
        if any(isinstance(t,FakeTensor) for t in (a,b,scales,out)) or not (a.is_cuda and a.dtype == torch.bfloat16 and a.ndim == 2
            and b.ndim == 2 and scales.ndim == 2 and out.ndim == 3 and gs == 128
            and b.dtype == torch.uint8 and scales.dtype == out.dtype == torch.float32
            and all(t.is_contiguous() and t.device == a.device for t in (a,b,scales,out))):
            return original(a,b,scales,out,gs)
        m,k = a.shape
        n = b.shape[1]
        key = f"{m}x{k}x{n}"
        with torch.cuda.device(a.device):
            capturing = torch.cuda.is_current_stream_capturing()
        STATE["calls"] += 1
        STATE["counts"][key] = STATE["counts"].get(key,0)+1
        if capturing:
            STATE["capture_counts"][key] = STATE["capture_counts"].get(key,0)+1
        variant = policy["selected"].get(key)
        if variant is None:
            return original(a,b,scales,out,gs)
        torch.ops.kp_dense_pair.partials(a,b,scales,out,variant)
        STATE["selected"] += 1
        STATE["selected_counts"][key] = STATE["selected_counts"].get(key,0)+1
        if capturing:
            STATE["capture_selected"] += 1
        elif checked.get(key,0) < check_limit:
            # All rows are independently ordered K256 FMAs. Bound actual-input checking
            # to four rows to avoid a large duplicate prefill workspace near32GiB.
            rows = min(m,4)
            reference = torch.empty((out.shape[0],rows,n),device=out.device,dtype=out.dtype)
            original(a[:rows],b,scales,reference,gs)
            checked[key] = checked.get(key,0)+1
            STATE["checked"] += 1
            STATE["checked_rows"] += rows
            if not torch.equal(out[:,:rows,:].view(torch.int32),reference.view(torch.int32)):
                STATE["mismatches"] += 1
                marker()
                raise RuntimeError("Actual-input dense partial mismatch: "+key)
            marker()
        if STATE["selected"] in (1,10,100,1000) or STATE["selected"] % 10000 == 0:
            marker()
        return None

    gemm._kp_dense_lds = True
    ops.gemm_w8a16_fp8_dense = gemm
    marker()
