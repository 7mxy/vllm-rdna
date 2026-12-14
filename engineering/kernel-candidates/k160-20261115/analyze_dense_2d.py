"""Conservative measured-shape policy for a future large-M full-model experiment."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
data=json.loads((ROOT/"dense-2d-isolated-a1/summary.json").read_text())
if not data["all_exact"]:
    raise RuntimeError("Numerical qualification required first")
groups={}
for row in data["timings"]:
    groups.setdefault((row["m"],row["k"],row["n"]),[]).append(row)
selected,table={},[]
for shape,rows in sorted(groups.items()):
    reference=rows[0]["production"]["median_us"]
    candidates={row["variant"]:row["candidate"]["median_us"] for row in rows}
    best=min(candidates,key=candidates.get)
    if candidates[1]<=candidates[best]*1.05:
        best=1
    ratio=reference/candidates[best]
    row=dict(m=shape[0],k=shape[1],n=shape[2],baseline_us=reference,variants_us=candidates,
        chosen_variant=best,speedup=ratio,selected=ratio>=1.12)
    if row["selected"]:
        selected["x".join(map(str,shape))]=best
    table.append(row)
    print(json.dumps(row),flush=True)
report=dict(default_off=True,selected=selected,table=table,
    library_sha256=hashlib.sha256((ROOT/"build-dense-2d-a1/kp_dense_2d_a1.so").read_bytes()).hexdigest(),
    numerical_cases=data["numerical_cases"],threshold=1.12,
    caveat="Partial-kernel microbenchmarks only; full-model prefill/latency/correctness and memory still required.")
with (ROOT/"dense-2d-policy.json").open("x") as stream:
    json.dump(report,stream,indent=2)
