"""Preserve the predeclared resource-triage rejection and verify restoration."""
import json
from pathlib import Path
from audit_long_decode16 import verify_j36

ROOT=Path(__file__).resolve().parent
proofs=json.loads((ROOT/"register-a30/cache-release-four-worker-proof.json").read_text())
report=dict(tag="register-a30",production=verify_j36(),verdict="RESOURCE_TRIAGE_REJECTED",
    numerical_failure=False,long_qualification_run=False,promoted=False,workers=[],
    note="Do not lower the predeclared32MiB driver-free gain criterion after observing4MiB. Target-parameter/KV pointer preservation does not separately enumerate draft parameters; unchanged live allocated bytes are also verified.")
for proof in proofs:
    report["workers"].append(dict(live_state_checks=proof["checks"],passed=proof["passed"],
        allocated_before=proof["before"]["allocated_bytes"],allocated_after=proof["after"]["allocated_bytes"],
        driver_free_before=proof["before"]["driver_free_bytes"],driver_free_after=proof["after"]["driver_free_bytes"],
        driver_free_gain=proof["driver_free_gain_bytes"],torch_reserved_reduction=proof["torch_reserved_reduction_bytes"]))
if len(proofs)!=4 or not all(proof["passed"] for proof in proofs):
    raise RuntimeError("Live-state preservation failure; do not describe as benefit-only rejection")
with (ROOT/"A30-CACHE-RELEASE-RESOURCE-TRIAGE.json").open("x") as stream:
    json.dump(report,stream,indent=2)
print(json.dumps(dict(verdict=report["verdict"],workers=report["workers"],restoration_verified=True)))
