"""Default-off measured large-row2D dispatch; no change to ordinary decode paths."""
import functools
import hashlib
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
LIB_SHA="0037d6c2c88b8f17ad75de79dcf66c04c8b6d74276f0300d7ba4d6992352a418"
STATE=dict(calls=0,selected=0,checked=0,mismatches=0,recording_selected=0,counts={})


def verify_configuration():
    library=ROOT/"build-dense-2d-a1/kp_dense_2d_a1.so"
    path=ROOT/"dense-2d-policy.json"
    policy=json.loads(path.read_text())
    if hashlib.sha256(library.read_bytes()).hexdigest()!=LIB_SHA or policy["library_sha256"]!=LIB_SHA:
        raise RuntimeError("Large-row dense seal mismatch")
    return library,policy,hashlib.sha256(path.read_bytes()).hexdigest()


def install():
    if os.environ.get("DSV4_KP_DENSE_2D")!="1":
        return
    library,policy,policy_sha=verify_configuration()
    import torch
    from torch._subclasses.fake_tensor import FakeTensor
    from vllm import _custom_ops as ops
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
    if getattr(ops.gemm_w8a16_fp8_dense,"_kp_dense_2d",False):
        return
    torch.ops.load_library(str(library))
    original=ops.gemm_w8a16_fp8_dense
    checked={}

    def marker():
        destination=os.environ.get("ARM_OUT")
        if destination:
            with (Path(destination)/f"dense-2d-{os.getpid()}.json").open("w") as stream:
                json.dump(dict(sha256=LIB_SHA,policy_sha256=policy_sha,**STATE),stream)

    @functools.wraps(original)
    def gemm(a,b,scales,out,gs):
        if any(isinstance(t,FakeTensor) for t in (a,b,scales,out)) or not (
            a.is_cuda and a.dtype==torch.bfloat16 and a.ndim==b.ndim==scales.ndim==2
            and out.ndim==3 and gs==128 and b.dtype==torch.uint8
            and scales.dtype==out.dtype==torch.float32
            and all(t.device==a.device and t.is_contiguous() for t in (a,b,scales,out))):
            return original(a,b,scales,out,gs)
        m,k=a.shape
        n=b.shape[1]
        key=f"{m}x{k}x{n}"
        STATE["calls"]+=1
        variant=policy["selected"].get(key)
        if variant is None:
            return original(a,b,scales,out,gs)
        # The runtime warns HIP capture queries are unreliable on gfx1030.
        # Always skip reference work across the whole breakable recording context.
        recording=BreakableCUDAGraphCapture.current() is not None
        with torch.cuda.device(a.device):
            unsafe_to_check=recording or torch.cuda.is_current_stream_capturing()
        torch.ops.kp_dense_2d.partials(a,b,scales,out,variant)
        STATE["selected"]+=1
        STATE["counts"][key]=STATE["counts"].get(key,0)+1
        if recording:
            STATE["recording_selected"]+=1
        if not unsafe_to_check and checked.get(key,0)<3:
            rows=min(4,m)
            reference=torch.empty((out.shape[0],rows,n),device=out.device,dtype=out.dtype)
            original(a[:rows],b,scales,reference,gs)
            checked[key]=checked.get(key,0)+1
            STATE["checked"]+=1
            if not torch.equal(out[:,:rows,:].view(torch.int32),reference.view(torch.int32)):
                STATE["mismatches"]+=1
                marker()
                raise RuntimeError("Large-row actual-input partial mismatch: "+key)
            marker()
        if STATE["selected"] in (1,10,100,1000) or STATE["selected"]%10000==0:
            marker()
        return None

    gemm._kp_dense_2d=True
    ops.gemm_w8a16_fp8_dense=gemm
    marker()
