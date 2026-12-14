"""Replay saved layer-zero mHC residuals with checkpoint weights; no model changes."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import vllm._custom_ops  # noqa: F401 - register the unchanged native operators
from safetensors import safe_open
from vllm.models.deepseek_v4.amd.rdna.ops import _deterministic_mhc_mixes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prefix-capture", type=Path, required=True)
    parser.add_argument("--residual-capture", type=Path, required=True,
                        help="Actual saved T2 mHC residual tensor (FP32 cast of BF16)")
    parser.add_argument("--branch", choices=("attn", "ffn"), default="attn")
    parser.add_argument("--layer", type=int, choices=(0, 1), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=32)
    parser.add_argument("--test-native-projection", action="store_true",
                        help="Measure existing native split-K path, without changing dispatch")
    args = parser.parse_args()
    if args.output.exists() or args.repeats < 2:
        parser.error("Requires absent output and repeats >=2")
    with args.prefix_capture.open() as source:
        ids = json.loads(source.readline())["input_ids"]
    config_bytes = (args.model / "config.json").read_bytes()
    config = json.loads(config_bytes)
    index_bytes = (args.model / "model.safetensors.index.json").read_bytes()
    index = json.loads(index_bytes)["weight_map"]
    if len(ids) != 51 or config["hc_mult"] != 4 or config["hidden_size"] != 4096:
        raise ValueError("Requires the recorded 51-token HC4/D4096 case")
    with safe_open(args.model / index["embed.weight"], framework="pt", device="cpu") as source:
        embedding = source.get_slice("embed.weight")
        rows = torch.cat([embedding[t:t + 1, :] for t in ids]).to(torch.bfloat16)
    residual_cpu = rows.unsqueeze(1).repeat(1, 4, 1)
    capture_sha = None
    matched_checkpoint_embedding = None
    if args.residual_capture:
        capture_sha = hashlib.sha256(args.residual_capture.read_bytes()).hexdigest()
        captured = torch.load(args.residual_capture, map_location="cpu", weights_only=True)
        if not isinstance(captured, torch.Tensor):
            raise ValueError("Residual capture must contain a tensor")
        if captured.shape != residual_cpu.shape:
            raise ValueError("Saved residual must have shape [51, 4, 4096]")
        if captured.dtype not in (torch.float32, torch.bfloat16) or not torch.isfinite(captured).all():
            raise ValueError("Saved residual must be finite FP32 or BF16")
        if not torch.equal(captured, captured.to(torch.bfloat16).float()):
            raise ValueError("Saved FP32 residual is not exactly representable as BF16")
        matched_checkpoint_embedding = torch.equal(captured, residual_cpu)
        residual_cpu = captured.to(torch.bfloat16).contiguous()
    elif args.branch != "attn":
        parser.error("FFN replay requires an actual residual capture")
    parameters = {}
    for suffix in ("fn", "scale", "base"):
        name = f"layers.{args.layer}.hc_" + args.branch + "_" + suffix
        with safe_open(args.model / index[name], framework="pt", device="cpu") as source:
            parameters[suffix] = source.get_tensor(name).float().contiguous()
    if parameters["fn"].shape != (24, 16384):
        raise ValueError("Unexpected projection layout")
    oracle = residual_cpu.reshape(51, -1).double() @ parameters["fn"].double().t()
    residual = residual_cpu.cuda()
    fn, scale, base = (parameters[name].cuda() for name in ("fn", "scale", "base"))
    fixed_x = residual.reshape(51, -1).float()
    contiguous_rhs = fn.t().contiguous()
    cached = torch.matmul(residual.reshape(51, -1).float(), fn.t())
    def reference(mixes, x, s, b):
        normalized = mixes * torch.rsqrt(x.reshape(x.shape[0], -1).square().mean(-1, keepdim=True)
                                        + config["rms_norm_eps"])
        post = (torch.sigmoid(normalized[:, 4:8] * s[1] + b[4:8]) * 2).unsqueeze(-1)
        comb = (normalized[:, 8:] * s[2] + b[8:]).reshape(x.shape[0], 4, 4)
        comb = torch.softmax(comb, -1) + config["hc_eps"]
        comb = comb / (comb.sum(-2, keepdim=True) + config["hc_eps"])
        for _ in range(config["hc_sinkhorn_iters"] - 1):
            comb = comb / (comb.sum(-1, keepdim=True) + config["hc_eps"])
            comb = comb / (comb.sum(-2, keepdim=True) + config["hc_eps"])
        return normalized, post, comb

    oracle_stages = reference(oracle, residual_cpu.double(),
                              parameters["scale"].double(), parameters["base"].double())
    def delta(actual, expected):
        diff = (actual.double() - expected.double()).abs()
        return {"changed": int((actual != expected).sum()), "max_abs": float(diff.max()),
                "rms": float(diff.square().mean().sqrt())}
    report = {
        "scope": "Isolated fixed-input primitive, not full-model stability or routing proof",
        "stage_authority": "projection/post/comb/layer_input measured; normalized and reference_* separately reconstructed, not native internal captures",
        "residual_capture_sha256": capture_sha,
        "matched_checkpoint_embedding": matched_checkpoint_embedding,
        "branch": args.branch,
        "layer": args.layer,
        "strides": {"residual": list(residual.stride()), "fn": list(fn.stride()),
                    "fn_transposed": list(fn.t().stride())},
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "index_sha256": hashlib.sha256(index_bytes).hexdigest(),
        "effective_residual_bytes_sha256": hashlib.sha256(residual_cpu.view(torch.uint8).numpy().tobytes()).hexdigest(),
        "effective_parameter_bytes_sha256": {
            name: hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest()
            for name, value in parameters.items()
        },
        "device": torch.cuda.get_device_properties(0).gcnArchName,
        "input_shape": list(residual.shape), "projection_shape": list(fn.shape),
        "comparisons_per_mode": args.repeats - 1, "modes": [], "complete": False,
    }
    try:
        for mode in ("cached_projection", "recomputed_gemm", "fixed_input_gemm",
                     "contiguous_rhs_gemm", "fixed_order_projection"):
            first = None
            changed_runs = [0] * 7
            max_delta = [0.0] * 7
            changed_rows = set()
            row50_changed_runs = 0
            projection_error = 0.0
            for _ in range(args.repeats):
                if mode == "cached_projection":
                    mixes = cached
                elif mode == "recomputed_gemm":
                    mixes = torch.matmul(residual.reshape(51, -1).float(), fn.t())
                elif mode == "fixed_input_gemm":
                    mixes = torch.matmul(fixed_x, fn.t())
                elif mode == "contiguous_rhs_gemm":
                    mixes = torch.matmul(fixed_x, contiguous_rhs)
                else:
                    mixes = _deterministic_mhc_mixes(residual, fn)
                post, comb, layer_input = torch.ops._rocm_C.dsv4_mhc_pre_rdna(
                    residual, mixes, scale, base, config["rms_norm_eps"],
                    config["hc_eps"], config["hc_eps"], 2.0, config["hc_sinkhorn_iters"],
                )
                torch.cuda.synchronize()
                normalized, reference_post, reference_comb = reference(mixes, residual.float(), scale, base)
                values = [tensor.detach().float().cpu() for tensor in
                          (mixes, post, comb, layer_input, normalized, reference_post, reference_comb)]
                if first is None:
                    first_reference_error = [delta(values[i], expected) for i, expected in
                                             zip((4, 1, 2), oracle_stages, strict=True)]
                    torch.save({"projection": values[0], "normalized": values[4],
                                "post": values[1], "comb": values[2],
                                "reference_post": values[5], "reference_comb": values[6]},
                               args.output.with_name(args.output.stem + "-" + mode + ".pt"))
                projection_error = max(projection_error, float((values[0].double() - oracle).abs().max()))
                if first is None:
                    first = [tensor.clone() for tensor in values]
                    continue
                for i, (actual, expected) in enumerate(zip(values, first, strict=True)):
                    changed_runs[i] += int(not torch.equal(actual, expected))
                    max_delta[i] = max(max_delta[i], float((actual - expected).abs().max()))
                if changed_runs[0] == 1 and not torch.equal(values[0], first[0]):
                    torch.save({"first": first, "varying": values}, args.output.with_name(
                        args.output.stem + "-" + mode + "-variation.pt"))
                mask = values[3] != first[3]
                changed_rows.update(mask.any(dim=-1).nonzero().flatten().tolist())
                row50_changed_runs += int(bool(mask[50].any()))
            record = {
                "mode": mode,
                "stages": ["projection", "post", "comb", "layer_input", "normalized",
                           "reference_post", "reference_comb"],
                "changed_runs": changed_runs,
                "max_delta": max_delta,
                "layerinput_changed_positions": sorted(changed_rows),
                "last_row_changed_runs": row50_changed_runs,
                "max_projection_error_vs_cpu_float64": projection_error,
                "first_normalized_post_comb_error_vs_cpu_float64": first_reference_error,
                "input_unchanged": torch.equal(residual.cpu(), residual_cpu),
                "weight_unchanged": torch.equal(fn.cpu(), parameters["fn"]),
            }
            report["modes"].append(record)
            print(json.dumps(record), flush=True)
        if args.test_native_projection:
            first_native = None
            changes = [0, 0, 0]
            max_delta = [0.0, 0.0, 0.0]
            for _ in range(args.repeats):
                outputs = torch.ops._rocm_C.dsv4_mhc_pre_rdna(
                    residual, fn, scale, base, config["rms_norm_eps"],
                    config["hc_eps"], config["hc_eps"], 2.0, config["hc_sinkhorn_iters"])
                actual = [t.float().cpu() for t in outputs]
                if first_native is None:
                    first_native = [t.clone() for t in actual]
                    continue
                for i, (a, b) in enumerate(zip(actual, first_native, strict=True)):
                    changes[i] += int(not torch.equal(a, b))
                    max_delta[i] = max(max_delta[i], float((a - b).abs().max()))
            normalized64 = oracle_stages[0]
            pre64 = torch.sigmoid(normalized64[:, :4] * parameters["scale"][0].double()
                                  + parameters["base"][:4].double()) + config["hc_eps"]
            layer64 = (pre64.unsqueeze(-1) * residual_cpu.double()).sum(1)
            # Compare the same rows under different batch sizes/order. These are
            # separate measurements from the fixed-batch repetition above.
            shape_controls = []
            for indices in (list(range(1)), list(range(16)), list(range(17)),
                            list(range(50, -1, -1)), list(range(51)) * 2,
                            [i % 51 for i in range(256)], [i % 51 for i in range(512)]):
                idx = torch.tensor(indices, device=residual.device)
                outputs = torch.ops._rocm_C.dsv4_mhc_pre_rdna(
                    residual.index_select(0, idx), fn, scale, base,
                    config["rms_norm_eps"], config["hc_eps"], config["hc_eps"],
                    2.0, config["hc_sinkhorn_iters"])
                shape_controls.append({"indices": indices, "differences": [
                    delta(a.float().cpu(), b[indices])
                    for a, b in zip(outputs, first_native, strict=True)]})
            report["native_projection"] = {
                "scope": "Existing native fn-input path; projection internals not exposed",
                "stages": ["post", "comb", "layer_input"],
                "changed_runs": changes, "max_delta": max_delta,
                "error_vs_cpu_float64": [delta(a, b) for a, b in zip(
                    first_native, (*oracle_stages[1:], layer64), strict=True)],
                "layerinput_vs_fp64_rounded_bf16": delta(
                    first_native[2], layer64.bfloat16().float()),
                "batch_composition_controls": shape_controls,
            }
            timings = []
            for n in (17, 256, 512):
                idx = torch.arange(n, device=residual.device) % 51
                batch = residual.index_select(0, idx)
                x32 = batch.reshape(n, -1).float()
                for name in ("baseline_projection_plus_native", "native_projection"):
                    def invoke():
                        m = torch.matmul(x32, fn.t()) if name.startswith("baseline") else fn
                        return torch.ops._rocm_C.dsv4_mhc_pre_rdna(
                            batch, m, scale, base, config["rms_norm_eps"],
                            config["hc_eps"], config["hc_eps"], 2.0, config["hc_sinkhorn_iters"])
                    for _ in range(5):
                        invoke()
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(20):
                        invoke()
                    end.record()
                    end.synchronize()
                    timings.append({"rows": n, "mode": name,
                                    "mean_ms": start.elapsed_time(end) / 20})
            report["native_projection"]["isolated_timing"] = timings
            torch.save(first_native, args.output.with_name(args.output.stem + "-native.pt"))
            print(json.dumps({k: v for k, v in report["native_projection"].items()
                              if k != "batch_composition_controls"}), flush=True)
        report["complete"] = True
    finally:
        with args.output.open("x") as output:
            json.dump(report, output, indent=2)


if __name__ == "__main__":
    main()
