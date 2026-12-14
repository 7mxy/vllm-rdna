"""Exact qualified partial-GEMM dispatch, integrated as a normal package module.

GPU eligibility, dispatch and partial selfcheck retain the qualified arithmetic.
Only immutable asset location, native-plugin identity and diagnostics differ.
"""
import functools
import json
import os
from .config import RELEASE_ID,verify_assets,proof_directory,live_flags

STATE=dict(library=None,sha256=None,policy_sha256=None,selected=0,checked=0,mismatches=0,
           calls=0,counts={},recording_selected=0,fallbacks=0)


def marker():
    path=proof_directory()/("k160-dense2d-worker-"+str(os.getpid())+".json")
    path.write_text(json.dumps(dict(STATE,release_id=RELEASE_ID,loader="vllm.general_plugins",runtime_flags=live_flags())))


def install():
    import torch
    from torch._subclasses.fake_tensor import FakeTensor
    from vllm import _custom_ops as ops
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
    current=ops.gemm_w8a16_fp8_dense
    if getattr(current,"_dsv4_k160_release",None)==RELEASE_ID:
        return
    if getattr(current,"_kp_dense_2d",False):
        raise RuntimeError("An unknown or benchmark dense2D dispatcher is already installed")
    library,policy,policy_sha=verify_assets()
    STATE.update(library=str(library),sha256=policy["library_sha256"],policy_sha256=policy_sha)
    torch.ops.load_library(str(library))
    original=current
    checked={}

    @functools.wraps(original)
    def gemm(a,b,scales,out,gs):
        if any(isinstance(t,FakeTensor) for t in (a,b,scales,out)) or not (
            a.is_cuda and a.dtype==torch.bfloat16 and a.ndim==b.ndim==scales.ndim==2
            and out.ndim==3 and gs==128 and b.dtype==torch.uint8
            and scales.dtype==out.dtype==torch.float32
            and all(t.device==a.device and t.is_contiguous() for t in (a,b,scales,out))):
            STATE["fallbacks"]+=1
            return original(a,b,scales,out,gs)
        m,k=a.shape
        n=b.shape[1]
        key=f"{m}x{k}x{n}"
        STATE["calls"]+=1
        variant=policy["selected"].get(key)
        if variant is None:
            STATE["fallbacks"]+=1
            return original(a,b,scales,out,gs)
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
    gemm._dsv4_k160_release=RELEASE_ID
    ops.gemm_w8a16_fp8_dense=gemm
    marker()


def require_installed():
    from vllm import _custom_ops as ops
    if getattr(ops.gemm_w8a16_fp8_dense,"_dsv4_k160_release",None)!=RELEASE_ID:
        raise RuntimeError("K160 dense2D dispatcher was replaced after native-plugin installation")
