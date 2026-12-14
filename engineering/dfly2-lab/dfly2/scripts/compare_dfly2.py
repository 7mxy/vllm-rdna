#!/usr/bin/env python3
"""DFly2 (CPU teacher-forced) vs DSpark (live, same texts) acceptance table.

usage: compare_dfly2.py WINDOW_RESULTS.json SCORES.json [SCORES2.json ...] > table.md
Pooling is exact from per-sample summaries: leading-run rate at slot j for a sample is
prod(per_pos_cond[:j+1]); pooled = anchor-weighted mean; mean_len_dD = 1 + sum_j<D run rate.
DSpark per_pos = accepted_at_pos_j / drafts (also a leading-run rate, depth 3).
"""
import json
import math
import sys


def run_rates(cond):
    out, p = [], 1.0
    for c in cond:
        p *= (c or 0.0)
        out.append(p)
    return out


def main():
    win = {s["name"]: s for s in json.load(open(sys.argv[1]))["samples"]}
    sc = {}
    for f in sys.argv[2:]:
        for k, v in json.load(open(f)).items():
            if not k.startswith("_"):
                sc[k.replace(".safetensors", "")] = v
    groups = {"short": [], "long": []}
    print("| sample | T | DSpark live len (k3) | DSpark per-pos | DFly2 len d3 | DFly2 len d5 | DFly2 leading-run per-pos (1..5) | anchors |")
    print("|---|---|---|---|---|---|---|---|")
    for name in sorted(sc, key=lambda n: (win[n]["kind"], n)):
        s, w = sc[name], win[name]
        rr = run_rates(s["per_pos_cond"])
        groups[w["kind"]].append((s, w, rr))
        print("| %s | %d | %.3f | %s | %.3f | %.3f | %s | %d |" % (
            name, s["T"], w["dspark"]["mean_len"], "/".join("%.2f" % x for x in w["dspark"]["per_pos"]),
            s["mean_len_d3"], s["mean_len_d5"], "/".join("%.2f" % x for x in rr), s["anchors"]))
    print()
    print("| group | n | DSpark pooled len | DSpark per-pos | DFly2 len d3 | DFly2 len d5 | DFly2 per-pos (leading run) | DFly2 cond per-pos | DFly2 d3 mean of per-prompt | DSpark mean of per-prompt |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for g, rows in groups.items():
        if not rows:
            continue
        dr = sum(w["dspark"]["drafts"] for _, w, _ in rows)
        acc = sum(w["dspark"]["accepted"] for _, w, _ in rows)
        dpos = [sum(w["dspark"]["pos"][str(i)] for _, w, _ in rows) / dr for i in range(3)]
        n = sum(s["anchors"] for s, _, _ in rows)
        rr = [sum(r[j] * s["anchors"] for s, _, r in rows) / n for j in range(5)]
        cond = [rr[0]] + [rr[j] / rr[j - 1] if rr[j - 1] else math.nan for j in range(1, 5)]
        print("| %s | %d | %.3f | %s | %.3f | %.3f | %s | %s | %.3f | %.3f |" % (
            g, len(rows), 1 + acc / dr, "/".join("%.3f" % x for x in dpos),
            1 + sum(rr[:3]), 1 + sum(rr), "/".join("%.3f" % x for x in rr),
            "/".join("%.3f" % x for x in cond),
            sum(s["mean_len_d3"] for s, _, _ in rows) / len(rows),
            sum(w["dspark"]["mean_len"] for _, w, _ in rows) / len(rows)))


if __name__ == "__main__":
    main()
