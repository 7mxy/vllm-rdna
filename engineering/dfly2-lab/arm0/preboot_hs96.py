"""Single-V620 parity and timing gate for larger cold expert route tiles."""

import json
from pathlib import Path
import statistics
import sys

import numpy as np
import torch
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor


def time_kernel(invoke):
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    invoke()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop)


def measure(entry, routes_per_expert, variants, output_dtypes=None, approximate=()):
    experts = 12
    _, width, row_bytes = entry["shape"]
    inner = entry["in_features"]
    packed = np.memmap(
        entry["file"], mode="r", offset=entry["data_offset"], dtype=np.uint8,
        shape=(experts, width, row_bytes),
    )
    host = torch.empty(packed.shape, dtype=torch.uint8, pin_memory=True)
    np.copyto(host.numpy(), packed)
    cold = get_accelerator_view_from_cpu_tensor(host)
    unused_hot = torch.empty((1, width, row_bytes), dtype=torch.uint8, device="cuda")
    expert_ids = torch.arange(experts, dtype=torch.int32, device="cuda")
    emap = -1 - expert_ids
    begins = expert_ids * routes_per_expert
    ends = begins + routes_per_expert
    routes = experts * routes_per_expert
    tokens = torch.randperm(routes, dtype=torch.int32, device="cuda")
    activations = torch.randn(routes, inner, dtype=torch.bfloat16, device="cuda")
    dtype_by_name = output_dtypes or {}
    outputs = {
        name: torch.empty((routes, width), dtype=dtype_by_name.get(name, torch.float32), device="cuda")
        for name in variants
    }

    def run(name):
        rows_per_wave, tile, *options = variants[name]
        torch.ops.kp_iq.moe_gemv_hs3(
            activations, unused_hot, cold, emap, entry["ggml_type_id"], inner,
            expert_ids, begins, ends, tokens, outputs[name], rows_per_wave, tile, 2, *options,
        )

    names = list(variants)
    baseline = names[0]
    for name in names:
        run(name)
    exact = {}
    relative_error = {}
    for name in names[1:]:
        candidate = outputs[name]
        ref = outputs[baseline].to(candidate.dtype)
        bits = torch.int16 if candidate.dtype == torch.bfloat16 else torch.int32
        exact[name] = torch.equal(ref.view(bits), candidate.view(bits))
        if name in approximate:
            rel = (candidate.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-12)
            relative_error[name] = rel.item()
    timings = {name: [] for name in names}
    for repeat in range(5):
        order = names if repeat % 2 == 0 else list(reversed(names))
        for name in order:
            timings[name].append(time_kernel(lambda: run(name)))
    medians = {name: statistics.median(times) for name, times in timings.items()}
    return {
        "type": entry["ggml_type"],
        "routes_per_expert": routes_per_expert,
        "output_width": width,
        "input_width": inner,
        "bitwise": all(matched for name, matched in exact.items() if name not in approximate),
        "variant_bitwise": exact,
        "approximate_relative_l2": relative_error,
        "median_ms": medians,
        "speedup_by_variant": {name: medians[baseline] / medians[name] for name in names[1:]},
    }


def benchmark(out, library, variants, route_counts, output_dtypes=None, approximate=()):
    if torch.cuda.device_count() != 1:
        raise RuntimeError("The cold tile test requires one visible GPU")
    torch.ops.load_library(str(library))
    manifest = Path("/opt/deepseek-v41/model-storage/models/V41-IQ2XS-hybrid-local/kp_iq_manifest.json")
    entries = json.loads(manifest.read_text())
    torch.manual_seed(23)
    cases = []
    for weight_type in ("IQ2_XXS", "IQ2_XS", "IQ2_S"):
        for weight_name in ("w1", "w2"):
            entry = next(
                entry for name, entry in entries.items()
                if name.endswith("." + weight_name) and entry["ggml_type"] == weight_type
            )
            for routes in route_counts:
                case = measure(entry, routes, variants, output_dtypes, approximate)
                cases.append(case)
                print(json.dumps(case), flush=True)
    exact = all(case["bitwise"] for case in cases)
    out.write_text(json.dumps({"pass": exact, "approximate_variants": list(approximate), "cases": cases}, indent=2) + "\n")
    return 0 if exact else 7


if __name__ == "__main__":
    library = Path(__file__).resolve().parents[1] / "iq2port/kern/build/k26_hs96/kp_iq_k26_hs96.so"
    sys.exit(benchmark(Path(sys.argv[1]), library, {"64": (1, 64), "96": (1, 96)}, (64, 95, 97, 160, 192)))
