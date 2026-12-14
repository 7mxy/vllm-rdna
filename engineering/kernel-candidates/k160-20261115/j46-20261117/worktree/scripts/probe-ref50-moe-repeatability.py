"""Diagnose split-K FP32/BF16 repeatability using the unchanged Ref50 MoE op."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=64)
    args = parser.parse_args()
    if args.repeats < 2 or args.output.exists():
        parser.error("need repeats >= 2 and an absent output file")
    tree = Path("/opt/deepseek-v41/archive/framework-src/vllm-rdna-v031")
    extension_sha = hashlib.sha256((tree / "vllm/_rocm_C.abi3.so").read_bytes()).hexdigest()
    if extension_sha != "112f1a03c63a459694418d2251d85554b91300680d35cdab7a4b9cee04801041":
        raise RuntimeError("Ref50 extension mismatch")
    source = tree / "tests/kernels/quantization/test_mxfp4_rdna2.py"
    spec = importlib.util.spec_from_file_location("ref50_moe_tests", source)
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    provenance = {
        "kind": "provenance", "extension_sha256": extension_sha,
        "helper_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "note": "Synthetic inputs; not model-level causal or parity proof",
    }
    with args.output.open("x") as output:
        output.write(json.dumps(provenance) + "\n")
        output.flush()
        # Control K=512 has two split-K contributors. Production-like K has 8/16.
        for m, k, n in ((2, 512, 256), (4, 4096, 4096), (24, 2048, 4096)):
            torch.manual_seed(31)
            experts, topk = 8, 2
            x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
            blocks = x.float().view(m, k // 128, 128)
            amax = blocks.abs().amax(dim=-1).clamp_min(1e-4)
            a_scales = torch.exp2(torch.ceil(torch.log2(amax / 448.0))).to(
                torch.float8_e8m0fnu
            )
            a_q = (blocks / a_scales.float().unsqueeze(-1)).clamp(
                -448.0, 448.0
            ).to(torch.float8_e4m3fn).view(m, k)
            weights = helpers._make_e2m1_weights(experts, k, n)
            scales = helpers._make_ue8m0_scales(experts, k, n)
            routes = torch.randint(0, experts, (m, topk), device="cuda", dtype=torch.int32)
            si, ei, ntp = helpers.moe_align_block_size(routes, 1, experts)
            result = torch.empty(m * topk, n, dtype=torch.float32, device="cuda")
            reference = None
            counts = {"fp32_changed_runs": 0, "bf16_changed_runs": 0,
                      "max_fp32_abs_delta": 0.0, "max_bf16_changed_elements": 0}
            for _ in range(args.repeats):
                result.zero_()
                helpers.ops.moe_mxfp4_fp8_gemm_rdna2(
                    a_q, a_scales, result, weights, scales,
                    torch.empty(0, device="cuda"), si, ei, ntp,
                    topk, 1, False, 0,
                )
                torch.cuda.synchronize()
                if reference is None:
                    reference = result.clone()
                    rounded = reference.to(torch.bfloat16)
                    continue
                changed = int((result != reference).sum().item())
                bf16_changed = int((result.to(torch.bfloat16) != rounded).sum().item())
                counts["fp32_changed_runs"] += int(changed > 0)
                counts["bf16_changed_runs"] += int(bf16_changed > 0)
                counts["max_fp32_abs_delta"] = max(
                    counts["max_fp32_abs_delta"], float((result - reference).abs().max().item())
                )
                counts["max_bf16_changed_elements"] = max(
                    counts["max_bf16_changed_elements"], bf16_changed
                )
            record = {"kind": "case", "m": m, "k": k, "n": n,
                      "topk": topk, "block_size_m": 1,
                      "comparisons": args.repeats - 1, **counts}
            output.write(json.dumps(record) + "\n")
            output.flush()
            print(json.dumps(record), flush=True)
        output.write(json.dumps({"kind": "run-completed"}) + "\n")


if __name__ == "__main__":
    main()
