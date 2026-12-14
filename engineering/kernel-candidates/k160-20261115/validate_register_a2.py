"""Locked GPU0 numerical recheck plus safe host rejection and baseline fallback tests."""
import importlib.util
import json
import os
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "register-a2-isolated"
OUT.mkdir(exist_ok=False)
torch.cuda.set_device(0)
torch.ops.load_library(str(ROOT.parent / "kp_mm/build/as1/kp_mm_as1.so"))
torch.ops.load_library(str(ROOT / "build-register-a2/kp_mm_register_a2.so"))
gen = torch.Generator().manual_seed(20261115)
original_mm = torch.mm
checks, offset_checks = [], []


def equal(a, b):
    return torch.equal(a.view(torch.int32), b.view(torch.int32))


with torch.inference_mode(), (OUT / "cases.jsonl").open("x") as log:
    for m in range(1, 17):
        for n in (64, 160, 512, 1024, 2048):
            variant = 0 if n == 64 or (m <= 4 and n == 160) else 3
            for scale in (1.0, 0.02, 1e-18):
                x = (torch.randn((m, 4096), generator=gen) * scale).bfloat16().cuda()
                w = (torch.randn((n, 4096), generator=gen) * scale).bfloat16().cuda()
                reference = torch.ops.kp_mm_stagger.mm(x, w, variant)
                blas = original_mm(x, w.T, out_dtype=torch.float32)
                candidate = torch.ops.kp_mm_register.mm(x, w)
                row = dict(m=m, n=n, scale=scale, sealed_equal=equal(reference, candidate),
                           blas_equal=equal(blas, candidate))
                checks.append(row)
                log.write(json.dumps(row) + "\n")
                log.flush()
                if not row["sealed_equal"] or not row["blas_equal"]:
                    raise RuntimeError("Aligned A2 numerical mismatch")

    os.environ.update(DSV4_KP_MM_STAGGER="1", DSV4_KP_MM_REGISTER="1", DSV4_KP_MM_MAX_M="16",
                      DSV4_KP_MM_POLICY="rows16", DSV4_KP_MM_SELFCHECK="0", ARM_OUT=str(OUT))
    spec = importlib.util.spec_from_file_location("hook_a2_test", ROOT / "register-a2-hook/kp_mm_stagger_hook.py")
    hook = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hook)
    hook.install()
    for m in (1, 4, 16):
        for n in (64, 160, 1024, 2048):
            for ox, ow in ((0, 0), (1, 0), (0, 1), (1, 1), (2, 2), (3, 5), (7, 7), (8, 0), (0, 8)):
                xb = torch.randn((m*4096+8,), generator=gen).bfloat16().cuda()
                wb = torch.randn((n*4096+8,), generator=gen).bfloat16().cuda()
                x = xb[ox:ox+m*4096].view(m, 4096)
                w = wb[ow:ow+n*4096].view(n, 4096)
                assert x.is_contiguous() and w.is_contiguous()
                aligned = hook.aligned16(x, w)
                rejected = False
                try:
                    direct = torch.ops.kp_mm_register.mm(x, w)
                except RuntimeError as exc:
                    if "16-byte aligned" not in str(exc) or aligned:
                        raise
                    rejected = True
                if rejected == aligned:
                    raise RuntimeError("Incorrect direct-op alignment admission")
                reference = original_mm(x, w.T, out_dtype=torch.float32)
                result = torch.mm(x, w.T, out_dtype=torch.float32)
                row = dict(m=m, n=n, x_offset=ox, w_offset=ow, aligned=aligned,
                           direct_rejected=rejected, hook_equal=equal(reference, result))
                if aligned:
                    row["direct_equal"] = equal(reference, direct)
                offset_checks.append(row)
                log.write(json.dumps(row) + "\n")
                log.flush()
                if not row["hook_equal"] or (aligned and not row["direct_equal"]):
                    raise RuntimeError("Alignment fallback numerical mismatch")
    # Capture an actual hooked aligned path; guards and reference checks must not poison capture.
    x = torch.randn((4, 4096), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((160, 4096), device="cuda", dtype=torch.bfloat16)
    expected = original_mm(x, w.T, out_dtype=torch.float32)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = torch.mm(x, w.T, out_dtype=torch.float32)
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    if not equal(expected, captured):
        raise RuntimeError("Hooked graph result mismatch")

report = dict(aligned_cases=len(checks), offset_cases=len(offset_checks), all_exact=True,
              direct_rejections=sum(row["direct_rejected"] for row in offset_checks),
              hook_alignment_fallbacks=hook._state["alignment_fallbacks"],
              hooked_graph_exact=True, max_memory_allocated=torch.cuda.max_memory_allocated())
(OUT / "summary.json").write_text(json.dumps(report, indent=2))
print("REGISTER_A2_ISOLATED " + json.dumps(report), flush=True)
