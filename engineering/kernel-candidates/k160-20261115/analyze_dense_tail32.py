"""Audit isolated evidence and identify conservative tail-only follow-up keys."""
import hashlib
import json
from pathlib import Path
from audit_long_decode16 import verify_j36

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"dense-2d-tail-isolated-a32"
data=json.loads((OUT/"summary.json").read_text())
bytes_report=json.loads((OUT/"all-bytes.json").read_text())
old=json.loads((ROOT/"dense-2d-policy.json").read_text())
if not data["all_exact"] or data["numerical_cases"]!=180 or data["timing_cases"]!=90 or not all(row["all_bits_equal"] for row in bytes_report):
    raise RuntimeError("Incomplete isolated tail qualification")
library=ROOT/"build-dense-2d-a1/kp_dense_2d_a1.so"
if hashlib.sha256(library.read_bytes()).hexdigest()!=old["library_sha256"]:
    raise RuntimeError("Qualified library changed")
allowed=set(old["selected"].values())
groups={}
for row in data["timings"]:
    groups.setdefault((row["m"],row["k"],row["n"]),[]).append(row)
table=[]
for shape,rows in sorted(groups.items()):
    times={row["variant"]:row["candidate"]["median_us"] for row in rows}
    baseline=rows[0]["production"]["median_us"]
    candidates={variant:value for variant,value in times.items() if variant in allowed}
    chosen=min(candidates,key=candidates.get)
    if candidates[1]<=candidates[chosen]*1.05:
        chosen=1
    ratio=baseline/candidates[chosen]
    row=dict(m=shape[0],k=shape[1],n=shape[2],baseline_us=baseline,variants_us=times,
        chosen_variant=chosen,speedup=ratio,tail_followup=shape[0]==126 and ratio>=old["threshold"],
        raw_sample_evidence=rows)
    table.append(row)
report=dict(production=verify_j36(),all_exact=True,numerical_cases=180,timing_cases=90,all_byte_cases=len(bytes_report),
    max_torch_allocated=data["max_memory_allocated"],max_torch_reserved=data["max_memory_reserved"],
    threshold=old["threshold"],already_qualified_variants=sorted(allowed),table=table,
    candidate_policy_modified=False,promoted=False,
    caveat="Only126-row follow-up keys are proposed from observed510-row/128-chunk workload. Larger510/512 timings are retained, not activated without workload/footprint qualification. No full-model gain inferred.")
with (ROOT/"DENSE-TAIL-A32-ANALYSIS.json").open("x") as stream:
    json.dump(report,stream,indent=2)
print(json.dumps(dict(all_exact=True,numerical_cases=180,timing_cases=90,restoration_verified=True,
    table=[{key:value for key,value in row.items() if key!="raw_sample_evidence"} for row in table])))
