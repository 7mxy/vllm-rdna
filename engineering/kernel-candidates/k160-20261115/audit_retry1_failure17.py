"""Preserve the first retry's env-i boundary defect and verify J36 restoration."""
import json
from pathlib import Path
from audit_long_decode16 import verify_j36

ROOT=Path(__file__).resolve().parent
proof=json.loads((ROOT/"register-a37/bare-production-worker-proof.json").read_text())
regression=json.loads((ROOT/"A36-ENV-I-WHITELIST-CPU-REGRESSION-20261117.json").read_text())
if len(proof)!=4 or not all(row["environment_key_count"]==0 and row["missing_flags"] for row in proof) or not regression["passed"]:
    raise RuntimeError("Expected failure evidence or CPU correction proof missing")
report=dict(production=verify_j36(),attempt="A36 retry1/register-a37",measurements_collected=False,numerical_failure=False,
    demonstrated_defect="SPT_NOENV and zero flags set only in systemd Environment were removed by launcher env-i whitelist. CPU subprocess inheritance reproducer did not model this boundary; actual-whitelist CPU regression now does.",
    old_assertion_removed=False,new_assertion_bypassed=False,proof_before_guard=proof,
    correction="Inject only visibility1 and explicit disabled0 settings at sanitized exec boundary; preserve all existing assignments and executable/model arguments",
    cpu_regression="A36-ENV-I-WHITELIST-CPU-REGRESSION-20261117.json",production_promoted=False)
with (ROOT/"A36-RETRY1-ENV-I-FAILURE-AND-RESTORATION-20261117.json").open("x") as stream:
    json.dump(report,stream,indent=2)
print("Retry1 failure preserved; original sealed J36 restoration verified")
