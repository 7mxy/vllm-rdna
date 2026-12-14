"""Read-only recovery conclusion and demonstrated A36 harness-defect evidence."""
import hashlib
import json
from pathlib import Path
from audit_long_decode16 import verify_j36,check_disabled_configuration

ROOT=Path(__file__).resolve().parent
old_seals=json.loads((ROOT/"register-a36/source-seals.json").read_text())
old_prepare=json.loads((ROOT/"register-a36-prepare.json").read_text())
for name in ("bare_production_bracket36.py","model_window.py","prefill_bracket_window.py"):
    if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=old_seals[name]:
        raise RuntimeError("Preserved harness source changed: "+name)
if hashlib.sha256((ROOT/"register-a36-controller.py").read_bytes()).hexdigest()!=old_prepare["generated_sha256"]:
    raise RuntimeError("A36 generated controller no longer matches prepared source")
markers=[json.loads(path.read_text()) for path in (ROOT/"register-a36").glob("register-mm-*.json")]
active=[row for row in markers if row["calls"] and row["checked"]]
if len(active)!=4 or any(row["sha256"]!="65c395b1b4b11950f41cd74331549174692f3b6c9e7750a4f08a792c52a1d289" or row["mismatches"] for row in active):
    raise RuntimeError("Preserved A36 four-worker register activity not proven")
cpu=json.loads((ROOT/"A36-WORKER-TITLE-ENV-CPU-REGRESSION-20261117.json").read_text())
if not cpu["passed"]:
    raise RuntimeError("Required CPU reproducer failed")
check_disabled_configuration({"disabled":{}})
try:
    check_disabled_configuration({"negative":{"DSV4_HC_HEAD_DETERMINISTIC":"1"}})
except RuntimeError:
    pass
else:
    raise AssertionError("Enabled numerical experiment was accepted by configuration verifier")
audits={}
for name in ("A33-DENSE-TAIL-FULL-QUALIFICATION-AUDIT.json","register-a33-vs-register-a34-prefill-audit.json",
             "register-a35-vs-register-a34-prefill-audit.json"):
    row=json.loads((ROOT/name).read_text())
    if not row["passed"]:
        raise RuntimeError("Saved qualification audit did not pass: "+name)
    audits[name]=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
report=dict(production=verify_j36(),preserved_a36_active_mat2_workers=active,qualification_audit_sha256=audits,
    a36_diagnosis="Harness false negative: setproctitle relocates/clears initial proc-environ region. Guard queried psutil.Process.environ and defaulted missing register flag to0 although all four sealed register kernels ran and checked correctly.",
    a36_failure_evidence="register-a36-controller.py149-154;register-a36/candidate-launcher.sh96;register-a36/register-mm-*.json;vllm/utils/system_utils.py179-193;CPU reproduction report",
    operational_uncertainty_resolved=True,no_production_restart_issued=True,no_gpu_experiment_run=True,
    worker_proc_flags_note="All current worker proc-environ maps are empty. Configured experiment paths are disabled under sealed launcher/unit/manager evidence; empty proc maps are not claimed as live flag absence.",
    correction_plan="Private retry only: SPT_NOENV=1 before Python startup; keep original assertion, require explicit observable flag values, save proof before rejecting. New attempt tag preserves A36 failure.",
    current_authorization="Diagnostics, bounded qualification and approval-only release preparation; no production promotion or numerical-reference change")
with (ROOT/"A36-CAUSE-AND-OPERATIONAL-RECOVERY-20261117.json").open("x") as stream:
    json.dump(report,stream,indent=2)
print(json.dumps(dict(production_healthy=report["production"]["lan_health"]==200,
    workers=report["production"]["worker_pids"],experimental_configuration_disabled=report["production"]["experimental_configuration_disabled"],
    proc_environment_visibility=report["production"]["worker_proc_environment_available"],
    diagnosis=report["a36_diagnosis"],preserved_a36_register_workers=len(active))))
