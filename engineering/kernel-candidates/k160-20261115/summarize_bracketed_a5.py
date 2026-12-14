"""Conservative A5 comparison against the freshly repeated, identically ordered control."""
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parent
control = json.loads((ROOT / "j35-matched-repeat-after-a5.json").read_text())
candidate = json.loads((ROOT / "register-a5/matched-decode.json").read_text())
old_control = json.loads((ROOT / "j35-matched-cold3.json").read_text())
rows = []
for before, after, original in zip(control["runs"], candidate["runs"], old_control["runs"]):
    metrics = {}
    for key in ("aggregate_wall_tok_s", "mean_request_decode_tok_s"):
        a, b = before[key], after[key]
        metrics[key] = dict(control=a, candidate=b, delta_pct=100*(b/a-1))
    if before["steady_overlap"]:
        a = before["steady_overlap"]["aggregate_tok_s"]
        b = after["steady_overlap"]["aggregate_tok_s"]
        metrics["steady_aggregate_tok_s"] = dict(control=a,candidate=b,delta_pct=100*(b/a-1))
    rows.append(dict(concurrency=before["concurrency"],metrics=metrics,
        candidate_ids_equal_to_fresh_control=[a["token_ids"] == b["token_ids"]
            for a,b in zip(before["requests"],after["requests"])],
        repeated_control_ids_equal=[a["token_ids"] == b["token_ids"]
            for a,b in zip(before["requests"],original["requests"])],
        acceptance_equal=before["acceptance_delta"] == after["acceptance_delta"],
        request_accounting=before["uncontaminated_request_accounting"] and after["uncontaminated_request_accounting"]))
synthetic = {}
for label,tags in (("control",["j35-synthetic-r3","j35-synthetic-r4","j35-synthetic-r5"]),
                   ("candidate",["register-a5-synthetic-r0","register-a5-synthetic-r1","register-a5-synthetic-r2"])):
    rates = [json.loads((ROOT/tag/"target-check.json").read_text())["synthetic_c4_aggregate_wall_tok_s"] for tag in tags]
    synthetic[label] = dict(rates=rates,median=statistics.median(rates))
synthetic["median_delta_pct"] = 100*(synthetic["candidate"]["median"]/synthetic["control"]["median"]-1)
report = dict(real=rows,synthetic=synthetic,
    caveat="Fresh control used the same three synthetic runs before matched real benchmarks as A5. "
           "C4 history/acceptance variation is reported explicitly; no c3 gain claimed. No benchmark run discarded.")
with (ROOT / "BRACKETED-A5-PERFORMANCE.json").open("x") as stream:
    json.dump(report,stream,indent=2)
print(json.dumps(report),flush=True)
