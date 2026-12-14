"""Perturb unused SWA-only top-k values without changing model source."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from vllm.models.deepseek_v4.amd.rocm import combine_topk_swa_indices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-captures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output exists")
    snapshots = args.output.with_suffix("")
    snapshots.mkdir(exist_ok=False)
    n, window, width = 51, 128, 512
    start = torch.tensor([0, n], dtype=torch.int32, device="cuda")
    lengths = torch.tensor([n], dtype=torch.int32, device="cuda")
    variants = {
        "zeros": torch.zeros((n, width), dtype=torch.int32, device="cuda"),
        "negative": torch.full((n, width), -1, dtype=torch.int32, device="cuda"),
        "int32_max": torch.full((n, width), 2147483647, dtype=torch.int32, device="cuda"),
    }
    for index in (0, 1):
        path = args.stage_captures / f"case-{index:02d}" / "dump/vllm_L00_topk_indices.pt"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved.shape != (1, width) or not torch.isfinite(saved).all() or not torch.equal(saved, saved.round()):
            raise ValueError("Unexpected preserved index row")
        value = torch.zeros_like(variants["zeros"])
        value[-1] = saved[0].to(device="cuda", dtype=torch.int32)
        variants[f"preserved_case{index}_last_row"] = value
    report = {
        "scope": "SWA-only index-combine kernel, not complete model or sparse attention parity",
        "device": torch.cuda.get_device_name(0),
        "args": {"rows": n, "compress_ratio": 1, "top_k": 0, "N": 0,
                 "M": window + 512, "window_size": window},
        "cases": [], "complete": False,
    }
    try:
        for name, values in variants.items():
            indices, lens = combine_topk_swa_indices(
                values, start, lengths, lengths, window, 1, 0, window + 512, 0,
            )
            torch.cuda.synchronize()
            indices, lens = indices.cpu(), lens.cpu()
            columns = torch.arange(indices.shape[1], dtype=torch.int32).expand(n, -1)
            expected = torch.where(columns <= torch.arange(n)[:, None], columns, -1)
            expected_lens = torch.arange(1, n + 1, dtype=torch.int32)
            row = {"variant": name, "indices_equal_reference": torch.equal(indices, expected),
                   "lengths_equal_reference": torch.equal(lens, expected_lens),
                   "indices_sha256": hashlib.sha256(indices.numpy().tobytes()).hexdigest()}
            torch.save({"indices": indices, "lengths": lens}, snapshots / f"{name}.pt")
            report["cases"].append(row)
            print(json.dumps(row), flush=True)
        report["complete"] = True
    finally:
        with args.output.open("x") as output:
            json.dump(report, output, indent=2)
    return 0 if all(c["indices_equal_reference"] and c["lengths_equal_reference"] for c in report["cases"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
