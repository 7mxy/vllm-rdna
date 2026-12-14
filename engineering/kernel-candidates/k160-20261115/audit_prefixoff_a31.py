"""Separate completed numerical checks from an incompatible capacity protocol.

Never claim that A31 passed capacity or tools. Reuse separately completed A10
production-prefix-on gates only after checking the candidate's source seals.
"""
import json
from pathlib import Path
from audit_long_decode16 import verify_j36

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"register-a31"
report=dict(production=verify_j36(),errors=[],promoted=False,
    verdict="PREFIX_OFF_NUMERICS_PASSED; CAPACITY_PROTOCOL_INCOMPATIBLE_AND_TIMED_OUT",
    prefix_off_capacity_passed=False,prefix_off_tools_rerun=False,
    capacity_failure="Unchanged capacity_gate.py prewarms278K then reissues those prompts concurrently and requires cached_prompt_tokens>0.9*aggregate_prompt_tokens (lines119-124,161-164). Prefix-off doubles prefill work and makes its cache-reuse predicate unsatisfiable. A31 hit1100s; do not reinterpret as a model failure or waive this gate.")
try:
    config=json.loads((OUT/"run-config.json").read_text())
    if config["prefix_cache"]!="off":
        raise RuntimeError("Prefix-off run not proven")
    teacher=json.loads((ROOT/"register-a31-teacher59k/comparison.json").read_text())
    near=json.loads((ROOT/"register-a31-native-200k-vs-200k-reference.json").read_text())
    if not teacher["all_exact"] or not all(near[key] for key in
       ("identical_input_and_sampling","both_strict_exact","token_ids_equal","generated_token_logprob_fp32_bits_equal","ordered_top5_fp32_bits_equal")):
        raise RuntimeError("Completed original-reference numerical checks did not pass")
    if near["other_cached_prompt_tokens"]!=0:
        raise RuntimeError("Unexpected prefix-cache reuse")
    active=[json.loads(path.read_text()) for path in OUT.glob("dense-2d-*.json")]
    active=[row for row in active if row["selected"] and row["checked"]]
    if len(active)!=4 or any(row["mismatches"] or row["sha256"]!="0037d6c2c88b8f17ad75de79dcf66c04c8b6d74276f0300d7ba4d6992352a418" for row in active):
        raise RuntimeError("Actual-input dense worker checks failed")
    old=json.loads((ROOT/"register-a10/source-seals.json").read_text())
    new=json.loads((OUT/"source-seals.json").read_text())
    keys=("dense-2d-hook/sitecustomize.py","dense-2d-hook/dense_2d_hook.py","dense-2d-policy.json",
          "build-dense-2d-a1/kp_dense_2d_a1.so","build-register-a2/kp_mm_register_a2.so","register-a2-hook/kp_mm_stagger_hook.py","capacity_gate.py")
    if any(old[key]!=new[key] for key in keys):
        raise RuntimeError("Candidate/helper changed; cannot reuse A10 gates")
    previous=json.loads((ROOT/"DENSE-A10-COMPLETED-AUDIT.json").read_text())
    if not previous["passed"] or not previous["logged_gates"]["CAPACITY_GATE"]["pass"] or not all(previous["logged_gates"]["KP_TOOLS"].values()):
        raise RuntimeError("Earlier production-mode capacity/tools not qualified")
    report.update(run_config=config,teacher=teacher,near200k=near,actual_worker_proof=active,
        reused_production_prefix_on_capacity=previous["logged_gates"]["CAPACITY_GATE"],
        reused_production_tools=previous["logged_gates"]["KP_TOOLS"],identical_reused_source_seals={key:old[key] for key in keys},
        incomplete_capacity_files=[path.name for path in (ROOT/"register-a31-capacity").glob("*.json")],
        driver_vram=json.loads((OUT/"driver-vram-summary.json").read_text()))
    log=(ROOT/"dense-prefixoff-a31.log").read_text()
    if "CANDIDATE_OWNED_TREE_CLEANED" not in log or "subprocess.TimeoutExpired" not in log:
        raise RuntimeError("Expected bounded timeout/owned cleanup not proven")
except Exception as exc:
    report["errors"].append(repr(exc))
report["completed_evidence_audited"]=not report["errors"]
with (ROOT/"A31-PREFIX-OFF-NUMERICS-AND-PROTOCOL-FAILURE.json").open("x") as stream:
    json.dump(report,stream,indent=2)
print(json.dumps(dict(completed_evidence_audited=report["completed_evidence_audited"],errors=report["errors"],
    prefix_off_capacity_passed=False,production_mode_prior_gates_reused="reused_production_prefix_on_capacity" in report)))
raise SystemExit(0 if report["completed_evidence_audited"] else 1)
