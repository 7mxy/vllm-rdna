"""Audit focused self-repeats, distinguishing infrastructure from bitwise stability."""
import json
from pathlib import Path
import re
import sys
from audit_long_decode16 import verify_j36, metric_delta
from diagnose_long_lp16 import compare

ROOT=Path(__file__).resolve().parent
tag=sys.argv[1]
if not re.fullmatch(r"register-a[0-9]+",tag):
    raise ValueError("Invalid tag")
report=dict(tag=tag,errors=[],promoted=False)
try:
    report["production"]=verify_j36()
    config=json.loads((ROOT/tag/"run-config.json").read_text())
    if config["prefix_cache"]!="off":
        raise RuntimeError("Focused repeat requires cache off")
    folders=[ROOT/tag/("focus-r"+str(i))/"131072" for i in range(2)]
    plans=[json.loads((folder/"plan.json").read_text()) for folder in folders]
    rows=[json.loads((folder/"result.json").read_text()) for folder in folders]
    if plans[0]!=plans[1]:
        raise RuntimeError("Repeat inputs/sampling differ")
    counts=[{name:metric_delta(row,name) for name in ("prompt_tokens_cached_total","request_success_total","num_preemptions_total")} for row in rows]
    if any(x!=dict(prompt_tokens_cached_total=0.,request_success_total=1.,num_preemptions_total=0.) for x in counts):
        raise RuntimeError("Repeat request/cache accounting failure")
    if any(len(row["token_ids"])!=row["usage"]["completion_tokens"] or len(row["logprobs"])!=512 or
           sum(n for _,n in row["events"])!=512 or row["usage"]["prompt_tokens"]+512>204800 for row in rows):
        raise RuntimeError("Repeat lengths/context incomplete")
    report["self_comparison"]=compare(*rows)
    report["bitwise_stable"]=not report["self_comparison"]["mismatched_values"]
    report["request_accounting"]=counts
    report["plans"]=plans
    markers=[json.loads(path.read_text()) for path in (ROOT/tag).glob("dense-2d-*.json")]
    active=[x for x in markers if x["selected"] and x["checked"]]
    report["candidate_actual_worker_proofs"]=active
    if active and (len(active)!=4 or any(x["mismatches"] or x["sha256"]!="0037d6c2c88b8f17ad75de79dcf66c04c8b6d74276f0300d7ba4d6992352a418" for x in active)):
        raise RuntimeError("Candidate actual-input proof failure")
    log=(ROOT/("long-focus-"+tag.removeprefix("register-")+".log")).read_text()
    if "CANDIDATE_TESTS_COMPLETED" not in log or "CANDIDATE_OWNED_TREE_CLEANED" not in log:
        raise RuntimeError("Completion/cleanup missing")
except Exception as exc:
    report["errors"].append(repr(exc))
report["infrastructure_pass"]=not report["errors"]
with (ROOT/(tag+"-focused-audit.json")).open("x") as stream:
    json.dump(report,stream,indent=2)
print(json.dumps({key:report.get(key) for key in ("infrastructure_pass","errors","bitwise_stable")}),flush=True)
raise SystemExit(0 if report["infrastructure_pass"] else 1)
