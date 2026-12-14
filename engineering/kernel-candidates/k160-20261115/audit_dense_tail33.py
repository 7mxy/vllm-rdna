"""Audit full tail-candidate qualification without claiming an unbracketed gain."""
import hashlib
import json
from pathlib import Path
from audit_long_decode16 import verify_j36,metric_delta

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"register-a33"
report=dict(production=verify_j36(),errors=[],promoted=False,
    performance_verdict="Await fresh18-key control and repeat; partial-kernel gains do not establish incremental model gain",
    numerical_scope="Original85 teacher-forced and near200K6generated LP/top5 FP32-bit gates; does not claim whole512-token long-trajectory equality under known unchanged HC-head nondeterminism")
try:
    log=(ROOT/"dense-tail-model-a33.log").read_text()
    gates={}
    for prefix in ("TEACHER_GATE","CAPACITY_GATE","KP_TOOLS"):
        gates[prefix]=json.loads(next(line[len(prefix)+1:] for line in log.splitlines() if line.startswith(prefix+" ")))
    near=json.loads((ROOT/"register-a33-native-200k-vs-200k-reference.json").read_text())
    if not gates["TEACHER_GATE"]["all_exact"] or not gates["CAPACITY_GATE"]["pass"] or not all(gates["KP_TOOLS"].values()):
        raise RuntimeError("Completed qualification gate failed")
    if not all(near[key] for key in ("identical_input_and_sampling","both_strict_exact","token_ids_equal","generated_token_logprob_fp32_bits_equal","ordered_top5_fp32_bits_equal")):
        raise RuntimeError("Near200K original-reference bit check failed")
    active=json.loads((OUT/"dense-tail-actual-worker-proof.json").read_text())
    if len(active)!=4 or any(row["mismatches"] or not row["checked"] or row["policy_sha256"]!="3fdf7cc14415bd6b7c95b620f82d0142c010782e756730118603e128c24f5ba6" or
        not any(key.startswith("126x") and count for key,count in row["counts"].items()) for row in active):
        raise RuntimeError("Actual four-worker new-policy/tail checks failed")
    prefill=[]
    for size in (8192,32768,59000,131072,200000):
        row=json.loads((OUT/"prefill"/("register-a33-prefill-"+str(size)+".json")).read_text())
        counts={name:metric_delta(row,name) for name in ("prompt_tokens_cached_total","request_success_total","num_preemptions_total")}
        if counts!=dict(prompt_tokens_cached_total=0.,request_success_total=1.,num_preemptions_total=0.):
            raise RuntimeError("Cold-prefill accounting/cache check failed")
        old=json.loads((ROOT/"register-a12/prefill"/("register-a12-prefill-"+str(size)+".json")).read_text())
        if old["prompt_ids_sha256"]!=row["prompt_ids_sha256"] or old["output"]!=row["output"]:
            raise RuntimeError("Prefill input/output does not match historical control")
        prefill.append(dict(prompt_tokens=size,prompt_ids_sha256=row["prompt_ids_sha256"],prefill_tok_s=row["prefill_tok_s"],
                            usage=row["usage"],accounting=counts,input_output_equal_old=True))
    if not all(text in log for text in ("CANDIDATE_TESTS_COMPLETED","CANDIDATE_OWNED_TREE_CLEANED")):
        raise RuntimeError("Owned cleanup/completion missing")
    config=json.loads((OUT/"run-config.json").read_text())
    if config["prefix_cache"]!="on":
        raise RuntimeError("Warm-capacity test requires production prefix-on mode")
    report.update(gates=gates,near200k=near,actual_workers=active,prefill=prefill,run_config=config,
        driver_vram=json.loads((OUT/"driver-vram-summary.json").read_text()),
        source_seals=json.loads((OUT/"source-seals.json").read_text()))
except Exception as exc:
    report["errors"].append(repr(exc))
report["passed"]=not report["errors"]
with (ROOT/"A33-DENSE-TAIL-FULL-QUALIFICATION-AUDIT.json").open("x") as stream:
    json.dump(report,stream,indent=2)
print(json.dumps(dict(passed=report["passed"],errors=report["errors"],production_restored=True,prefill=report.get("prefill"))))
raise SystemExit(0 if report["passed"] else 1)
