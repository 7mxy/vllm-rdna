"""Opt-in frozen-argument native GEMM replay; actual model output untouched."""
import functools
import hashlib
import json
import os
from pathlib import Path

import torch

context = None
_count = 0


def digest(tensor):
    return hashlib.sha256(tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()


def version(tensor):
    if not isinstance(tensor,torch.Tensor) or tensor.is_inference():
        return None
    return tensor._version


def install(module):
    original=module.ops.moe_mxfp4_fp8_gemm_rdna2

    @functools.wraps(original)
    def gemm(*args,**kwargs):
        global _count
        result=original(*args,**kwargs)
        active=context
        if os.environ.get('DSV4_MOE_SUBSTAGE_DIR') and active is not None:
            from moe_substage_probe import capture_native
            capture_native(args)
        if os.environ.get('DSV4_MOE_NATIVE_REPEATS')=='0':
            return result
        directory=os.environ.get('DSV4_MOE_PROBE_DIR')
        if not directory or active is None or _count>=24:
            return result
        _count+=1
        output=args[2]
        baseline=output.detach().cpu().clone()
        before={str(i):digest(args[i]) for i in (0,1,5,6,7,8)}
        versions=[version(t) for t in args]
        repeats=[]
        for _ in range(8):
            probe_args=list(args)
            probe_args[2]=torch.zeros_like(output)
            original(*probe_args,**kwargs)
            actual=probe_args[2].detach().cpu()
            repeats.append(dict(sha256=digest(actual),differing=int((baseline!=actual).sum()),
                max_abs=float((baseline.float()-actual.float()).abs().max()),
                bf16_differing=int((baseline.to(torch.bfloat16)!=actual.to(torch.bfloat16)).sum())))
        after={str(i):digest(args[i]) for i in (0,1,5,6,7,8)}
        if before!=after or versions!=[version(t) for t in args]:
            raise RuntimeError('Frozen native GEMM probe mutated inputs')
        packet=dict(context=active,sequence=_count,baseline_sha256=digest(baseline),
            input_sha256=before,argument_shapes=[list(t.shape) if isinstance(t,torch.Tensor) else t for t in args],
            argument_dtypes=[str(t.dtype) if isinstance(t,torch.Tensor) else None for t in args],
            repeats=repeats,model_output_unchanged=torch.equal(output.detach().cpu(),baseline),
            scope='Eight sequential native calls with exact same arguments except independent zeroed output buffers')
        target=Path(directory)
        target.mkdir(exist_ok=True)
        path=target/('native-gemm-%02d.json'%_count)
        with path.open('x') as stream:
            json.dump(packet,stream,indent=2)
        return result
    module.ops.moe_mxfp4_fp8_gemm_rdna2=gemm
