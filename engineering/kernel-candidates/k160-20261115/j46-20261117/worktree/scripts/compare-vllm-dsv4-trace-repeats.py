#!/usr/bin/env python3
"""Compare two forward-stamped DeepSeek V4 tensor traces."""

from __future__ import annotations

import argparse
import fnmatch
import json
import re
from pathlib import Path

import torch

FORWARD_RE = re.compile(r"^(?P<prefix>.*)_f(?P<forward>\d+)(?P<suffix>_.*\.pt)$")


def load_tensor(path: Path) -> torch.Tensor:
    value = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{path} did not contain a tensor")
    return value


def compare(left: torch.Tensor, right: torch.Tensor) -> dict[str, object]:
    if left.shape != right.shape:
        return {
            "exact": False,
            "left_shape": list(left.shape),
            "right_shape": list(right.shape),
            "error": "shape mismatch",
        }

    unequal = left != right
    differing_values = int(unequal.sum().item())
    result: dict[str, object] = {
        "exact": differing_values == 0,
        "shape": list(left.shape),
        "dtype": str(left.dtype),
        "differing_values": differing_values,
        "total_values": left.numel(),
    }
    if differing_values == 0:
        result["max_abs"] = 0.0
        result["differing_rows"] = 0
        result["first_differing_row"] = None
        return result

    delta = (left.to(torch.float64) - right.to(torch.float64)).abs()
    result["max_abs"] = float(delta.max().item())
    if left.ndim == 0:
        result["differing_rows"] = 1
        result["first_differing_row"] = 0
    else:
        row_diff = unequal.reshape(left.shape[0], -1).any(dim=1)
        rows = row_diff.nonzero(as_tuple=False).flatten()
        result["differing_rows"] = int(rows.numel())
        result["first_differing_row"] = int(rows[0].item())
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace_dir", type=Path)
    parser.add_argument("--left", type=int, default=0)
    parser.add_argument("--right", type=int, default=1)
    parser.add_argument(
        "--ignore",
        action="append",
        default=[],
        help="glob matched against the forward-neutral tensor filename",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    left_stem = f"_f{args.left:02d}"
    comparisons: dict[str, dict[str, object]] = {}
    ignored: list[str] = []
    missing: list[str] = []

    for left_path in sorted(args.trace_dir.glob(f"*{left_stem}_*.pt")):
        match = FORWARD_RE.match(left_path.name)
        if match is None or int(match.group("forward")) != args.left:
            continue
        right_name = (
            f"{match.group('prefix')}_f{args.right:02d}{match.group('suffix')}"
        )
        right_path = args.trace_dir / right_name
        key = f"{match.group('prefix')}{match.group('suffix')}"
        if any(fnmatch.fnmatch(key, pattern) for pattern in args.ignore):
            ignored.append(key)
            continue
        if not right_path.exists():
            missing.append(right_name)
            continue
        comparisons[key] = compare(load_tensor(left_path), load_tensor(right_path))

    differing = {
        name: metrics for name, metrics in comparisons.items() if not metrics["exact"]
    }
    artifact = {
        "trace_dir": str(args.trace_dir),
        "left_forward": args.left,
        "right_forward": args.right,
        "compared_tensors": len(comparisons),
        "exact_tensors": len(comparisons) - len(differing),
        "differing_tensors": len(differing),
        "ignored_tensors": ignored,
        "missing_right_tensors": missing,
        "differences": differing,
    }
    rendered = json.dumps(artifact, indent=2, sort_keys=True)
    print(rendered)
    if args.output is not None:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 1 if differing or missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
