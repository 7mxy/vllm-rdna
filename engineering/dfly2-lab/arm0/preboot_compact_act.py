"""One-GPU raw-bit check for the compact gate and up projections."""

import json
from pathlib import Path
import sys

import torch


def main(out):
    if torch.cuda.device_count() != 1:
        raise RuntimeError("The compact activation check requires one visible GPU")
    library = Path(__file__).resolve().parents[1] / "iq2port/kern/build/k31_hscompact/kp_iq_k31_hscompact.so"
    torch.ops.load_library(str(library))
    torch.manual_seed(23)
    results = []
    for shape in ((1, 16), (17, 128), (512, 2304), (4096, 2304)):
        gate = torch.randn(shape, device="cuda") * 8
        up = torch.randn(shape, device="cuda") * 11
        weights = torch.rand(shape[0], device="cuda")
        gate.view(-1)[0] = -0.0
        up.view(-1)[0] = 0.0
        compact_gate = gate.to(torch.bfloat16)
        compact_up = up.to(torch.bfloat16)
        for limit in (None, 1.0, 7.0):
            clamp = 0.0 if limit is None else limit
            use_clamp = int(limit is not None)
            baseline = torch.ops.kp_iq.moe_act(gate, up, weights, clamp, use_clamp)
            candidate = torch.ops.kp_iq.moe_act(compact_gate, compact_up, weights, clamp, use_clamp)
            results.append({
                "shape": shape,
                "clamp": limit,
                "bitwise": torch.equal(baseline.view(torch.int16), candidate.view(torch.int16)),
            })
    exact = all(record["bitwise"] for record in results)
    result = {"pass": exact, "cases": results}
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    return 0 if exact else 7


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
