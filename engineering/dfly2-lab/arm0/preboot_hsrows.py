"""Compare cold IQ2 kernel workgroup shapes using real packed expert weights."""

import json
from pathlib import Path
import sys

import torch

from preboot_hs96 import benchmark


def check_route_sum():
    # Model output shape and the non-contiguous reduction axis used by the exchange.
    reports = []
    for count, width in ((1, 16), (31, 128), (128, 5120), (2048, 5120)):
        values = torch.randn(count, 6, width, dtype=torch.bfloat16, device="cuda")
        # Vary exponents to expose changes in grouping and cancellation.
        scales = torch.tensor([1., 16., 16384., 0.125, 0.00390625, 4194304.],
                              dtype=values.dtype, device=values.device)
        values.mul_(scales.view(1, -1, 1))
        previous = torch.empty((count, width), dtype=values.dtype, device=values.device)
        proposed = torch.empty_like(previous)

        def peak(fn):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            fn()
            torch.cuda.synchronize()
            return torch.cuda.max_memory_allocated() - before

        baseline_bytes = peak(lambda: previous.copy_(values.float().sum(1).to(previous.dtype)))
        candidate_bytes = peak(lambda: proposed.copy_(values.sum(1, dtype=torch.float32)))
        reports.append({
            "shape": tuple(values.shape),
            "bitwise": torch.equal(previous.view(torch.int16), proposed.view(torch.int16)),
            "baseline_peak_increment_bytes": baseline_bytes,
            "candidate_peak_increment_bytes": candidate_bytes,
        })
    return reports


if __name__ == "__main__":
    builds = Path(__file__).resolve().parents[1] / "iq2port/kern/build"
    library = builds / "k27_hsrows/kp_iq_k27_hsrows.so"
    unrolled = builds / "k28_hsstore/kp_iq_k28_hsstore.so"
    variants = {"1x64": (1, 64), "1x48": (1, 48), "2x48": (2, 48), "2x64": (2, 64)}
    if unrolled.is_file():
        library = unrolled
        variants["1x64-unrolled"] = (1, 64, True)
    output_dtypes = {}
    compact = builds / "k29_hsout/kp_iq_k29_hsout.so"
    if (builds.parent / "BUILD-k29_hsout.json").is_file() and compact.is_file():
        library = compact
        variants["1x64-compact-down"] = (1, 64)
        output_dtypes["1x64-compact-down"] = torch.bfloat16
    out = Path(sys.argv[1])
    rc = benchmark(out, library, variants, (33, 64, 97, 128, 192), output_dtypes)
    results = json.loads(out.read_text())
    results["route_sum"] = check_route_sum()
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({"cold_tiles_exact": rc == 0, "route_sum": results["route_sum"]}), flush=True)
    # The following decode arm uses the original kernel. Candidate parity
    # controls later use of these kernels, while an execution error still fails preboot.
