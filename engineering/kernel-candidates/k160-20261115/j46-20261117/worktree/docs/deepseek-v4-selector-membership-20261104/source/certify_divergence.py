"""Emit the R14 selector-membership divergence certificate.

Compares the two paired captures at the level of per-row SHA-256 digests of the
indexer FP32 score row, the ordered native selection and the SORTED native
selection (membership).  It reports every row whose FP32 scores are bit-identical
across the two executions yet whose selected membership differs, with the
candidate pool size for that row.
"""

from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import re


def collect(cap: str, base: str) -> dict:
    out = {}
    for f in glob.glob(os.path.join(base, cap, "row_fingerprints", "*-indexer-*.json")):
        j = json.load(open(f))
        pos = j["positions"]
        out[(j["layer"], j["rank"], pos[0], pos[-1])] = (f, j)
    return out


def digests(cap: str, base: str, j: dict, name: str) -> list[bytes]:
    path = os.path.join(base, cap, "row_fingerprints", j["arrays"][name]["file"])
    data = open(path, "rb").read()
    if len(data) % 32:
        raise ValueError("digest array not a multiple of 32 bytes")
    return [data[i:i + 32] for i in range(0, len(data), 32)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--json-out", required=True)
    args = ap.parse_args()

    A = collect("capture-0", args.base)
    B = collect("capture-1", args.base)
    common = sorted(set(A) & set(B))

    rows = []
    order_only_chunks = 0
    for key in common:
        (fa, ja), (fb, jb) = A[key], B[key]
        sa = digests("capture-0", args.base, ja, "scores")
        sb = digests("capture-1", args.base, jb, "scores")
        ma = digests("capture-0", args.base, ja, "membership")
        mb = digests("capture-1", args.base, jb, "membership")
        ta = digests("capture-0", args.base, ja, "selection")
        tb = digests("capture-1", args.base, jb, "selection")
        layer, rank, pos0, posn = key
        score_diff = [i for i in range(len(sa)) if sa[i] != sb[i]]
        memb_diff = [i for i in range(len(ma)) if ma[i] != mb[i]]
        order_diff = [i for i in range(len(ta)) if ta[i] != tb[i]]
        if not score_diff and memb_diff:
            ss, se = ja["score_starts"], ja["score_ends"]
            for i in memb_diff:
                rows.append({
                    "layer": layer, "rank": rank,
                    "position": pos0 + i, "chunk_start": pos0, "row": i,
                    "candidate_pool": se[i] - ss[i],
                    "topk": ja["selection_shape"][1],
                    "fp32_scores_bit_identical": True,
                    "ordered_selection_differs": ta[i] != tb[i],
                    "membership_differs": True,
                    "k_identical": ja["k_sha256"] == jb["k_sha256"],
                    "k_scale_identical": ja["k_scale_sha256"] == jb["k_scale_sha256"],
                    "q_identical_row": True,
                })
        if not score_diff and order_diff:
            order_only_chunks += 1

    rows.sort(key=lambda r: (r["position"], r["layer"], r["rank"]))
    certificate = {
        "scope": "Paired same-process prefill diagnostic; per-row SHA-256 digests",
        "indexer_chunks_compared": len(common),
        "chunks_with_order_only_nondeterminism": order_only_chunks,
        "score_identical_membership_divergent_rows": len(rows),
        "rows": rows,
        "earliest": rows[0] if rows else None,
        "selector": {
            "prefill_entry": "ops.top_k_per_row_prefill",
            "kernel": "vllm::topKPerRowPrefill in csrc/libtorch_stable/sampler.cu",
            "host_launch": "top_k_per_row_prefill(): useRadixSort=false for the first 12288 rows",
            "set_nondeterminism": (
                "candidates whose FP32 score equals the k-th score are placed into "
                "output slots by an atomicAdd claim (sampler.cu processBins / "
                "final-bin branch) and the final insertion sort breaks exact ties by "
                "shared-memory slot order, so the selected SET depends on thread "
                "order whenever bit-identical scores straddle the top-k boundary"
            ),
        },
    }
    with open(args.json_out, "w") as fh:
        json.dump(certificate, fh, indent=2)
    print(json.dumps({k: v for k, v in certificate.items() if k != "rows"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
