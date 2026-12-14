"""Offline replay of the captured raw indexer selector inputs (position 58995).

Consumes the raw FP32 score rows and raw int32 selection buffers that the R13
paired run captured for one logical row per (rank, layer) at the final prefill
position, plus the FP8 q/k/k_scale.  It never writes into the capture.

It answers, for every captured (rank, layer):
  * are the native selection invariants satisfied?
  * does the native SET equal the deterministic descending-score/ascending-index
    reference?
  * is there an exact-score tie at the top-512 boundary?
and, across the two executions, whether score bits and membership are equal.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import selector_reference as sr

DT = {"torch.float32": "f", "torch.int32": "i", "torch.float8_e4m3fn": "B"}


def load_records(base: str, capture: str) -> dict:
    out = {}
    for f in glob.glob(os.path.join(base, capture, "indexer_inputs", "*.json")):
        j = json.load(open(f))
        key = (j["key"][1], j["key"][3])  # (rank, layer)
        out[key] = j
    return out


def component(base: str, capture: str, j: dict, name: str):
    c = j["components"][name]
    if not c["present"]:
        return None
    path = os.path.join(base, capture, "indexer_inputs", c["file"])
    with open(path, "rb") as fh:
        data = fh.read()
    if c["dtype"] == "torch.float32":
        return sr.load_f32(data)
    if c["dtype"] == "torch.int32":
        return sr.load_i32(data)
    return data  # raw fp8 bytes


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    A = load_records(args.base, "capture-0")
    B = load_records(args.base, "capture-1")
    common = sorted(set(A) & set(B))
    report = {"common_records": len(common), "rows": [], "summary": {}}

    bad_invariants = []
    native_ne_reference = []
    tie_rows = []
    score_diff = []
    memb_diff = []

    for (rank, layer) in common:
        ja, jb = A[(rank, layer)], B[(rank, layer)]
        sa = component(args.base, "capture-0", ja, "scores")
        sb = component(args.base, "capture-1", jb, "scores")
        ta = component(args.base, "capture-0", ja, "selection")
        tb = component(args.base, "capture-1", jb, "selection")
        start, end, k = ja["score_start"], ja["score_end"], len(ta)
        c = sr.cutoff(sa, start, end, k)
        inv = sr.validate_native_selection(ta, start, end, k)
        ref = sr.deterministic_set(sa, start, end, k)
        nat = {v for v in ta if v >= 0}
        scores_equal = sa == sb
        memb_equal = sorted(ta) == sorted(tb)
        row = {
            "rank": rank, "layer": layer, "pool": end - start, "k": k,
            "kth_bits": "%08x" % sr.f32_bits(c.kth_value),
            "n_above": c.n_above, "n_equal": c.n_equal, "n_slots": c.n_slots,
            "ambiguous": c.ambiguous,
            "native_ok": inv["ok"], "native_eq_reference": nat == ref,
            "scores_equal": scores_equal, "membership_equal": memb_equal,
            "native_unique": inv["unique"], "native_in_range": inv["in_range"],
        }
        report["rows"].append(row)
        if not inv["ok"]:
            bad_invariants.append(row)
        if nat != ref:
            native_ne_reference.append(row)
        if c.ambiguous:
            tie_rows.append(row)
        if not scores_equal:
            score_diff.append(row)
        if not memb_equal:
            memb_diff.append(row)

    report["summary"] = {
        "rows": len(report["rows"]),
        "invariant_failures": len(bad_invariants),
        "native_ne_reference": len(native_ne_reference),
        "ambiguous_cutoffs": len(tie_rows),
        "score_diff_rows": len(score_diff),
        "membership_diff_rows": len(memb_diff),
    }
    if args.json_out:
        with open(args.json_out, "w") as fh:
            json.dump(report, fh, indent=2)
    print(json.dumps(report["summary"], indent=2))
    for r in native_ne_reference[:10]:
        print("native != reference:", r)
    for r in tie_rows[:10]:
        print("ambiguous cutoff:", r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
