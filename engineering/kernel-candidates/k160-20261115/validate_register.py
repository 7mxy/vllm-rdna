"""Isolated bitwise contract and warmed-graph timings; run only under GPU lock."""
import json
from pathlib import Path
import statistics
import time

import torch

ROOT = Path(__file__).resolve().parent
KP = ROOT.parent
torch.cuda.set_device(0)
torch.ops.load_library(str(KP / "kp_mm/build/as1/kp_mm_as1.so"))
torch.ops.load_library(str(ROOT / "build-register-a1/kp_mm_register_a1.so"))
gen = torch.Generator().manual_seed(20261115)
checks = []
timings = []


def equal(a, b):
    return torch.equal(a.view(torch.int32), b.view(torch.int32))


def graph_time(fn):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(40):
            value = fn()
    samples = []
    for _ in range(5):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / 40)
    graph.replay()
    torch.cuda.synchronize()
    return dict(median_us=statistics.median(samples), min_us=min(samples),
                samples_us=samples), value.clone()


with (ROOT / "register-isolated.jsonl").open("x") as log:
    for m in range(1, 17):
        for n in (64, 160, 512, 1024, 2048):
            variant = 0 if n == 64 or (m <= 4 and n == 160) else 3
            for case, scale in enumerate((1.0, 0.02, 1e-18)):
                x = (torch.randn((m, 4096), generator=gen) * scale).bfloat16().cuda()
                w = (torch.randn((n, 4096), generator=gen) * scale).bfloat16().cuda()
                reference = torch.ops.kp_mm_stagger.mm(x, w, variant)
                blas = torch.mm(x, w.T, out_dtype=torch.float32)
                candidate = torch.ops.kp_mm_register.mm(x, w)
                row = dict(m=m, n=n, case=case, scale=scale,
                           sealed_equal=equal(reference, candidate),
                           blas_equal=equal(blas, candidate),
                           sealed_blas_equal=equal(reference, blas))
                for _ in range(2):
                    row["sealed_equal"] &= equal(reference, torch.ops.kp_mm_register.mm(x, w))
                checks.append(row)
                log.write(json.dumps(dict(kind="exactness", **row)) + "\n")
                log.flush()
                if not row["sealed_equal"] or not row["blas_equal"]:
                    print("MISMATCH " + json.dumps(row), flush=True)
                if case == 0 and m in (1, 2, 3, 4, 8, 12, 16):
                    old_t, old_out = graph_time(lambda: torch.ops.kp_mm_stagger.mm(x, w, variant))
                    new_t, new_out = graph_time(lambda: torch.ops.kp_mm_register.mm(x, w))
                    timing = dict(m=m, n=n, reference=old_t, candidate=new_t,
                                  graph_equal=equal(old_out, new_out),
                                  speedup=old_t["median_us"] / new_t["median_us"])
                    timings.append(timing)
                    log.write(json.dumps(dict(kind="timing", **timing)) + "\n")
                    log.flush()
                    print(json.dumps(timing), flush=True)
                    # Light duty between shapes; the timing itself is warmed graph replay.
                    time.sleep(0.05)

report = dict(checks=checks, timings=timings,
              all_exact=all(r["sealed_equal"] and r["blas_equal"] for r in checks)
                        and all(r["graph_equal"] for r in timings),
              max_memory_allocated=torch.cuda.max_memory_allocated())
with (ROOT / "register-isolated.json").open("x") as stream:
    json.dump(report, stream, indent=2)
print("REGISTER_RESULT " + json.dumps({k: report[k] for k in ("all_exact", "max_memory_allocated")}), flush=True)
raise SystemExit(0 if report["all_exact"] else 1)
