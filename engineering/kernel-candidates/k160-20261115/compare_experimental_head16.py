"""Honest old-versus-experimental trajectory comparison; never waive old gates."""
import json
from pathlib import Path
from diagnose_long_lp16 import compare

ROOT=Path(__file__).resolve().parent
reference=json.loads((ROOT/"register-a27/focus-r0/131072/result.json").read_text())
report=dict(experimental="register-a27/focus-r0",production_reference_changed=False,comparisons=[])
for tag in ("register-a16","register-a17"):
    for repeat in range(2):
        old=json.loads((ROOT/tag/("focus-r"+str(repeat))/"131072/result.json").read_text())
        item=compare(old,reference)
        item.update(old_tag=tag,repeat=repeat)
        report["comparisons"].append(item)
report["caveat"]="This quantifies the reference-order change; self-repeatability does not make these old-versus-new differences disappear or approve a tolerance."
with (ROOT/"A27-EXPERIMENTAL-VS-OLD-TRAJECTORIES.json").open("x") as stream:
    json.dump(report,stream,indent=2)
for item in report["comparisons"]:
    print(json.dumps({key:value for key,value in item.items() if key!="mismatches"}))
