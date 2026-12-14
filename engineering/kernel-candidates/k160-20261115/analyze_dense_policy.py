"""Select only measured, clearly faster shapes for an experimental full-model dispatch."""
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parent
data = json.loads((ROOT/"dense-pair-isolated-a1/summary.json").read_text())
if not data["all_exact"]:
    raise RuntimeError("Numerical gate must pass before selection")
groups = {}
for row in data["timings"]:
    key = (row["m"],row["k"],row["n"])
    groups.setdefault(key,[]).append(row)
table, selected = [], {}
for shape, rows in sorted(groups.items()):
    m,k,n = shape
    baseline = rows[0]["production"]["median_us"]
    choices = {row["variant"]:row["candidate"]["median_us"] for row in rows}
    # Variants1/2 compile to the identical kernel except at M9..16.
    if not 9 <= m <= 16:
        choices[1] = statistics.median([value for row in rows if row["variant"] in (1,2)
                                        for value in row["candidate"]["samples_us"]])
        choices.pop(2,None)
    best = min(choices,key=choices.get)
    if choices[0] <= choices[best]*1.05:
        best = 0  # Prefer simpler scalar decode when within5% of the observed best.
    speedup = baseline/choices[best]
    entry = dict(m=m,k=k,n=n,baseline_us=baseline,variants_us=choices,
                 chosen_variant=best,speedup=speedup,selected=speedup >= 1.12)
    table.append(entry)
    if entry["selected"]:
        selected[f"{m}x{k}x{n}"] = best
    print(json.dumps(entry),flush=True)
report = dict(library_sha256=hashlib.sha256((ROOT/"build-dense-pair-a1/kp_dense_pair_a1.so").read_bytes()).hexdigest(),
    selected=selected,table=table,threshold=1.12,default_off=True,
    caveat="Candidate policy only. Untimed shapes fall back; duplicate same-code variants pooled. "
           "Individual partial-kernel speedups are not full-model or full-pipeline gains.")
with (ROOT/"dense-pair-policy.json").open("x") as stream:
    json.dump(report,stream,indent=2)
