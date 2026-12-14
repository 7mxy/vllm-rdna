"""Reconstruct layer-zero strict-FP32 post from captured coefficients on CPU."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open


def strict_post(residual, x, post, comb):
    # Separate eager float32 multiply/add operations match native strict mode.
    outputs = []
    for j in range(4):
        acc = comb[:, 0, j, None] * residual[:, 0]
        for i in range(1, 4):
            acc = acc + comb[:, i, j, None] * residual[:, i]
        outputs.append(acc + post[:, j] * x)
    return torch.stack(outputs, dim=1).to(torch.bfloat16).float()


def difference(actual, expected):
    mask = actual != expected
    return {
        "changed_elements": int(mask.sum()),
        "max_abs": float((actual - expected).abs().max()),
        "changed_positions": mask.reshape(mask.shape[0], -1).any(dim=-1).nonzero().flatten().tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output exists")
    summary = json.loads((args.captures / "summary.json").read_text())
    if not summary.get("complete"):
        raise ValueError("Incomplete capture")
    config_bytes = (args.model / "config.json").read_bytes()
    if hashlib.sha256(config_bytes).hexdigest() != summary["model_config_sha256"]:
        raise ValueError("Checkpoint config identity mismatch")
    config = json.loads(config_bytes)
    if config["hc_mult"] != 4:
        raise ValueError("Reference only supports the verified HC=4 strict order")
    index_bytes = (args.model / "model.safetensors.index.json").read_bytes()
    index = json.loads(index_bytes)
    with safe_open(args.model / index["weight_map"]["embed.weight"], framework="pt", device="cpu") as source:
        embedding = source.get_slice("embed.weight")
        rows = torch.cat([embedding[t:t + 1, :] for t in summary["input_ids"]]).to(torch.bfloat16)
    residual = rows.float().unsqueeze(1).repeat(1, 4, 1)
    report = {
        "scope": "CPU strict-FP32 post operation with checkpoint embeddings; not full-model root-cause proof",
        "model_config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "index_sha256": hashlib.sha256(index_bytes).hexdigest(),
        "embedding_row_bytes_sha256": hashlib.sha256(rows.view(torch.uint8).numpy().tobytes()).hexdigest(),
        "cases": [],
    }
    first_coefficients = first_output = first_x = None
    for item in summary["cases"]:
        case = args.captures / f"case-{item['case']:02d}" / "dump"

        def load(stage, directory=case, manifest=item["manifest"]):
            name = manifest[f"L00:{stage}"]["file"]
            tensor = torch.load(directory / name, map_location="cpu", weights_only=True)
            if tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
                raise ValueError("Expected finite stored float32 activation")
            return tensor

        x, post, comb, observed = (load(s) for s in ("attn_out", "attn_post_mix", "attn_comb_mix", "post_attn"))
        if (x.shape != rows.shape or post.shape != (len(rows), 4, 1)
                or comb.shape != (len(rows), 4, 4) or observed.shape != residual.shape):
            raise ValueError("Capture is not full-prefix layer-zero activation")
        expected = strict_post(residual, x, post, comb)
        high_precision = strict_post(residual.double(), x.double(),
                                     post.double(), comb.double())
        if first_output is None:
            first_output, first_x, first_coefficients = observed, x, (post, comb)
        frozen = strict_post(residual, x, *first_coefficients)
        row = {
            "case": item["case"], "api_selected": item["selected_token"],
            "attention_output_vs_case0": difference(x, first_x),
            "post_kernel_vs_cpu_strict_reference": difference(observed, expected),
            "post_kernel_vs_cpu_fp64_rounded_reference": difference(observed, high_precision),
            "observed_post_vs_case0": difference(observed, first_output),
            "counterfactual_case0_coefficients_vs_case0": difference(frozen, first_output),
        }
        report["cases"].append(row)
        print(json.dumps(row), flush=True)
    with args.output.open("x") as output:
        json.dump(report, output, indent=2)


if __name__ == "__main__":
    main()
