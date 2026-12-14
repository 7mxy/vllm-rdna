"""Future isolated GPU0 prefill experiment; not executable beside a resident model."""
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import time

import torch
import vllm
from vllm import _custom_ops

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"dense-2d-isolated-a1"
OUT.mkdir(exist_ok=False)
if Path(vllm.__file__).resolve().parent != Path("/opt/deepseek-v41/model-storage/dsv4-j35-runtime/vllm"):
    raise RuntimeError("Reference runtime mismatch")
torch.cuda.set_device(0)
torch.ops.load_library(str(ROOT/"build-dense-2d-a1/kp_dense_2d_a1.so"))
directory=Path("/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-perf-20261023")
reference=directory/"libdense_mtile_m32.so"
if hashlib.sha256(reference.read_bytes()).hexdigest() != "22384f9ad64ea4dfde045369faf91db69354e39c5ae255963bd7914576defe0a":
    raise RuntimeError("Actual prefill reference seal mismatch")
spec=importlib.util.spec_from_file_location("dense2d_m32_reference",directory/"dense_loader.py")
loader=importlib.util.module_from_spec(spec)
spec.loader.exec_module(loader)
(OUT/"provenance.json").write_text(json.dumps(dict(reference=str(reference),
    candidate=json.loads((ROOT/"BUILD-dense-2d-a1.json").read_text()),
    scope="Exact raw partials/sum-cast and warmed partial-kernel timings; no full-model gain claim"),indent=2))


def equal(a,b):
    return torch.equal(a.view(torch.int32),b.view(torch.int32))


def production(a,w,s,p):
    if a.shape[0]>=32:
        loader.run(32,a,w,s,p,128,prefetch16=False)
    else:
        torch.ops._rocm_C.gemm_w8a16_fp8_dense(a,w,s,p,128)


def timed(fn):
    for _ in range(3): fn()
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(20): fn()
    samples=[]
    for _ in range(5):
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record(); graph.replay(); end.record(); end.synchronize()
        samples.append(start.elapsed_time(end)*1000/20)
    return dict(median_us=statistics.median(samples),samples_us=samples)


checks,timings=[],[]
gen=torch.Generator().manual_seed(20261116)
with torch.inference_mode(),(OUT/"cases.jsonl").open("x") as log:
    for m in (3,32,64,126,128,256,510):
        for k,n in ((4096,1024),(1024,8192),(4096,1536),(2048,4096),(512,4096),(12288,4096)):
            for pattern in (0,1):
                a=torch.randn((m,k),generator=gen).bfloat16().cuda()
                codes=torch.randint(0,254,(k,n),generator=gen,dtype=torch.int16)
                codes+=(codes>=127).to(torch.int16)
                w=codes.to(torch.uint8).cuda()
                s=((torch.rand((k//128,n),generator=gen)*0.02+0.001) if not pattern else
                   torch.pow(2.,torch.randint(-12,1,(k//128,n),generator=gen).float())).cuda()
                p=torch.empty((k//256,m,n),dtype=torch.float32,device="cuda")
                q=torch.empty_like(p)
                production(a,w,s,p)
                for variant in range(5):
                    torch.ops.kp_dense_2d.partials(a,w,s,q,variant)
                    row=dict(m=m,k=k,n=n,pattern=pattern,variant=variant,partials_exact=equal(p,q),
                        bf16_exact=torch.equal(p.sum(0).bfloat16().view(torch.int16),q.sum(0).bfloat16().view(torch.int16)))
                    checks.append(row); log.write(json.dumps(dict(kind="numerical",**row))+"\n"); log.flush()
                    if not row["partials_exact"] or not row["bf16_exact"]:
                        raise RuntimeError("2D numerical mismatch: "+json.dumps(row))
                if pattern==0 and m in (32,64,128):
                    baseline=timed(lambda:production(a,w,s,p))
                    for variant in range(5):
                        result=timed(lambda:torch.ops.kp_dense_2d.partials(a,w,s,q,variant))
                        row=dict(m=m,k=k,n=n,variant=variant,production=baseline,candidate=result,
                                 speedup=baseline["median_us"]/result["median_us"])
                        timings.append(row); log.write(json.dumps(dict(kind="timing",**row))+"\n"); log.flush()
                        print("DENSE_2D_TIMING "+json.dumps(row),flush=True)
                    time.sleep(0.05)
    # Explicit all-byte case, including both NaNs and signed zeros; no approximate comparison.
    a=torch.ones((64,512),dtype=torch.bfloat16,device="cuda")
    w=torch.arange(256,dtype=torch.int32).to(torch.uint8).repeat(512,1).cuda()
    s=torch.full((4,256),0.02,dtype=torch.float32,device="cuda")
    p=torch.empty((2,64,256),dtype=torch.float32,device="cuda"); q=torch.empty_like(p)
    production(a,w,s,p)
    byte_checks=[]
    for variant in range(5):
        torch.ops.kp_dense_2d.partials(a,w,s,q,variant)
        byte_checks.append(dict(variant=variant,all_bits_equal=equal(p,q)))
    (OUT/"all-bytes.json").write_text(json.dumps(byte_checks,indent=2))
    if not all(row["all_bits_equal"] for row in byte_checks):
        raise RuntimeError("2D all-byte numerical mismatch")
report=dict(all_exact=True,numerical_cases=len(checks),timing_cases=len(timings),checks=checks,timings=timings,
            max_memory_allocated=torch.cuda.max_memory_allocated(),max_memory_reserved=torch.cuda.max_memory_reserved())
(OUT/"summary.json").write_text(json.dumps(report,indent=2))
print("DENSE_2D_RESULT "+json.dumps({key:report[key] for key in (
    "all_exact","numerical_cases","timing_cases","max_memory_allocated","max_memory_reserved")}),flush=True)
