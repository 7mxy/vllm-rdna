"""Correctly named log audit of the experimental HC-head reference study.

Preserve the initial generic audit's missing-log failure; do not reinterpret
experimental self-repeatability as passing the unchanged old-reference gate.
"""
from pathlib import Path

path=Path(__file__).resolve().parent/"audit_focus16.py"
source=path.read_text()
changes=[
    ('"long-focus-"','"head-determinism-"'),
    ('tag+"-focused-audit.json"','tag+"-head-determinism-audit.json"'),
    ('report["plans"]=plans','''report["plans"]=plans
    report["numerical_reference_status"]="EXPERIMENTAL deterministic original-BLAS order, not an approved replacement for the old reference"
    report["prior_generic_audit_note"]="Generic audit expected long-focus log name and failed after successful bitwise comparison; original failed audit preserved"
    head_proofs=json.loads((ROOT/tag/"hc-head-actual-worker-proof.json").read_text())
    if len([x for x in head_proofs if x["calls"]])!=4 or any(x["errors"] or x["calls"]!=x["flag_restored"] for x in head_proofs):
        raise RuntimeError("Experimental HC-head worker proof failed")
    report["hc_head_actual_worker_proofs"]=head_proofs'''),
]
for old,new in changes:
    if source.count(old)!=1:
        raise RuntimeError("Experimental audit derivation mismatch")
    source=source.replace(old,new)
exec(compile(source,str(path),"exec"),dict(__file__=str(path),__name__="__main__"))
