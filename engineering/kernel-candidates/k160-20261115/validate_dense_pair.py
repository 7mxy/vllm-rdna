"""Future isolated GPU0 test only; never launch beside a resident serving experiment."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import time

import torch
import vllm
from vllm import _custom_ops as ops

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "dense-pair-isolated-a1"
OUT.mkdir(exist_ok=False)
package = Path(vllm.__file__).resolve().parent
if package != Path("/opt/deepseek-v41/model-storage/dsv4-j35-runtime/vllm"):
    raise RuntimeError("Dense reference must come from frozen production runtime")
torch.cuda.set_device(0)
if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx1030"):
    raise RuntimeError("Wrong GPU architecture")
torch.ops.load_library(str(ROOT / "build-dense-pair-a1/kp_dense_pair_a1.so"))
torch.ops.load_library(str(ROOT.parent / "prod-j33/kp_dense_d2.so"))
reference_dir = Path("/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-perf-20261023")
reference_library = reference_dir / "libdense_mtile_m32.so"
reference_sha = hashlib.sha256(reference_library.read_bytes()).hexdigest()
if reference_sha != "22384f9ad64ea4dfde045369faf91db69354e39c5ae255963bd7914576defe0a":
    raise RuntimeError("Actual production prefill reference binary changed")
spec = importlib.util.spec_from_file_location("k160_actual_m32_reference", reference_dir / "dense_loader.py")
mt32 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mt32)
native_gemm = torch.ops._rocm_C.gemm_w8a16_fp8_dense
provenance = dict(vllm_package=str(package), libraries={str(path): hashlib.sha256(path.read_bytes()).hexdigest()
    for path in list(package.glob("_C*.so"))+list(package.glob("_rocm_C*.so"))},
    prefill_reference=dict(library=str(reference_library),sha256=reference_sha,selector=32),
    candidate=json.loads((ROOT / "BUILD-dense-pair-a1.json").read_text()),
    dense_environment={key: value for key, value in os.environ.items() if "DENSE" in key},
    scope="Raw split-K partials and same sum/cast; no target activation quantization changes or full-model speed claim.")
(OUT / "provenance.json").write_text(json.dumps(provenance, indent=2))


def equal(a, b):
    return torch.equal(a.view(torch.int32), b.view(torch.int32))


def timed(fn):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    count = 20
    with torch.cuda.graph(graph):
        for _ in range(count):
            output = fn()
    samples = []
    for _ in range(5):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end)*1000/count)
    return dict(median_us=statistics.median(samples), samples_us=samples)


checks, timings = [], []
generator = torch.Generator().manual_seed(20261115)
shapes = [(4096,1024), (1024,8192), (4096,1536), (2048,4096), (512,4096), (12288,4096)]
with torch.inference_mode(), (OUT / "cases.jsonl").open("x") as log:
    scalar = torch.ops.kp_dense_pair.decode(False)
    packed = torch.ops.kp_dense_pair.decode(True)
    # Both lanes enumerate every byte, including signed zeros, subnormals and both NaNs.
    decoder = dict(all512_bits_equal=equal(scalar, packed))
    cpu_codes = torch.arange(256, dtype=torch.int32).to(torch.uint8)
    cpu_values = cpu_codes.view(torch.float8_e4m3fn).float()
    finite = torch.isfinite(cpu_values)
    decoder["finite_values_match_cpu_fp8_bits"] = equal(scalar[:,0][finite.cuda()], cpu_values[finite].cuda())
    if not decoder["all512_bits_equal"]:
        a_bits, b_bits = scalar.view(torch.int32).cpu().tolist(), packed.view(torch.int32).cpu().tolist()
        decoder["mismatches"] = [dict(code=index,lane=lane,scalar_bits=f"{a_bits[index][lane]&0xffffffff:08x}",
            paired_bits=f"{b_bits[index][lane]&0xffffffff:08x}") for index in range(256)
            for lane in range(2) if a_bits[index][lane] != b_bits[index][lane]]
    (OUT / "decoder.json").write_text(json.dumps(decoder, indent=2))
    if not all(decoder.values()):
        raise RuntimeError("Packed decode mismatch; do not continue GEMM/performance tests")
    for m in (1,2,3,4,8,12,16,32,64,128,510):
        for k, n in shapes:
            for pattern in (0, 1):
                x = torch.randn((m,k), generator=generator).bfloat16().cuda()
                codes = torch.randint(0,254,(k,n),generator=generator,dtype=torch.int16)
                codes += (codes >= 127).to(torch.int16)  # Exclude only the two NaN bytes.
                w = codes.to(torch.uint8).cuda()
                if pattern:
                    scales = torch.pow(2.0, torch.randint(-12,1,(k//128,n),generator=generator).float()).cuda()
                else:
                    scales = (torch.rand((k//128,n),generator=generator)*0.02+0.001).cuda()
                reference = torch.empty((k//256,m,n),device="cuda",dtype=torch.float32)
                native = torch.empty_like(reference)
                candidate = torch.empty_like(reference)
                use_vec2 = 9 <= m <= 16 and (k,n) in {(1024,8192),(2048,4096),(4096,1536)}

                def production():
                    if m >= 32:
                        mt32.run(32,x,w,scales,reference,128,prefetch16=False)
                    elif use_vec2:
                        torch.ops.kp_dense.partials(x,w,scales,reference,128,0)
                    else:
                        native_gemm(x,w,scales,reference,128)
                    return reference

                production()
                native_gemm(x,w,scales,native,128)
                if not equal(reference,native):
                    raise RuntimeError("Existing production/native reference disagreement")
                for variant in (0,1,2):
                    torch.ops.kp_dense_pair.partials(x,w,scales,candidate,variant)
                    row = dict(m=m,k=k,n=n,pattern=pattern,variant=variant,
                               partials_exact=equal(reference,candidate),
                               bf16_result_exact=torch.equal(reference.sum(0).bfloat16().view(torch.int16),
                                                             candidate.sum(0).bfloat16().view(torch.int16)))
                    checks.append(row)
                    log.write(json.dumps(dict(kind="numerical", **row))+"\n")
                    log.flush()
                    if not row["partials_exact"] or not row["bf16_result_exact"]:
                        raise RuntimeError("Dense pair numerical mismatch: "+json.dumps(row))
                if pattern == 0 and m in (1,2,3,4,12,16,128):
                    baseline = timed(production)
                    for variant in (0,1,2):
                        def run():
                            torch.ops.kp_dense_pair.partials(x,w,scales,candidate,variant)
                            return candidate
                        timing = timed(run)
                        entry = dict(m=m,k=k,n=n,variant=variant,production=baseline,candidate=timing,
                                     speedup=baseline["median_us"]/timing["median_us"])
                        timings.append(entry)
                        log.write(json.dumps(dict(kind="timing", **entry))+"\n")
                        log.flush()
                        print("DENSE_PAIR_TIMING "+json.dumps(entry),flush=True)
                    time.sleep(0.05)
    report = dict(all_exact=True, numerical_cases=len(checks), timing_cases=len(timings),
                  checks=checks,timings=timings,max_memory_allocated=torch.cuda.max_memory_allocated(),
                  max_memory_reserved=torch.cuda.max_memory_reserved(),
                  caveat="Partial-kernel timings only. Full pipeline and full-model A/B still required before integration.")
    (OUT / "summary.json").write_text(json.dumps(report,indent=2))
    print("DENSE_PAIR_RESULT "+json.dumps({key:report[key] for key in (
        "all_exact","numerical_cases","timing_cases","max_memory_allocated","max_memory_reserved")}),flush=True)
