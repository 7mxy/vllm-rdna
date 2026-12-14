"""Add measured126-row tails only; preserve the validated18-key policy file."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
old_path=ROOT/"dense-2d-policy.json"
if hashlib.sha256(old_path.read_bytes()).hexdigest()!="69bb4b436f56d718b1da065543fdc6d06427f5fee09122d817528b6bd4738cb0":
    raise RuntimeError("Original qualified policy changed")
old=json.loads(old_path.read_text())
data=json.loads((ROOT/"dense-2d-tail-isolated-a32/summary.json").read_text())
previous=json.loads((ROOT/"dense-2d-isolated-a1/summary.json").read_text())
if not data["all_exact"] or data["numerical_cases"]!=180 or data["timing_cases"]!=90:
    raise RuntimeError("Tail numerical/timing qualification incomplete")
groups={}
for row in data["timings"]:
    if row["m"]==126:
        groups.setdefault((row["m"],row["k"],row["n"]),[]).append(row)
selected=dict(old["selected"])
additions=[]
for (m,k,n),rows in sorted(groups.items()):
    times={row["variant"]:row["candidate"]["median_us"] for row in rows}
    allowed=set(old["selected"].values())
    best=min(allowed,key=times.get)
    corresponding=old["selected"][f"128x{k}x{n}"]
    chosen=corresponding if times[corresponding]<=times[best]*1.05 else best
    baseline=rows[0]["production"]["median_us"]
    ratio=baseline/times[chosen]
    if ratio<old["threshold"]:
        continue
    key=f"{m}x{k}x{n}"
    if key in selected:
        raise RuntimeError("Tail proposal would overwrite an existing key")
    selected[key]=chosen
    additions.append(dict(key=key,variant=chosen,baseline_us=baseline,candidate_us=times[chosen],speedup=ratio,
        selection="Reuse corresponding128-row kernel configuration when within5% of fastest already-qualified variant"))
if len(additions)!=6 or any(selected[key]!=value for key,value in old["selected"].items()):
    raise RuntimeError("Expected six additive tail keys with no existing-key changes")
checks=previous["checks"]+data["checks"]
unique={(row["m"],row["k"],row["n"],row["pattern"],row["variant"]) for row in checks}
policy=dict(default_off=True,selected=selected,table=old["table"],tail_additions=additions,
    library_sha256=old["library_sha256"],threshold=old["threshold"],numerical_case_executions=len(checks),
    unique_numerical_cases=len(unique),previous_policy_sha256=hashlib.sha256(old_path.read_bytes()).hexdigest(),
    deferred_rows=[510,512],hc_head_policy="UNCHANGED original native BLAS",production_promoted=False,
    caveat="126-row observed prefill tails only; partial-kernel timings are not a full-model gain. Full-model qualification and bracketed measurements remain required.")
path=ROOT/"dense-2d-tail-policy.json"
with path.open("x") as stream:
    json.dump(policy,stream,indent=2)
report=dict(policy_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),library_sha256=policy["library_sha256"],
    original_policy_unchanged=True,original_keys=len(old["selected"]),selected_keys=len(selected),additions=additions,
    unique_numerical_cases=len(unique),default_off=True,production_promoted=False)
with (ROOT/"BUILD-DENSE-TAIL-POLICY-A33.json").open("x") as stream:
    json.dump(report,stream,indent=2)
print(json.dumps(report))
