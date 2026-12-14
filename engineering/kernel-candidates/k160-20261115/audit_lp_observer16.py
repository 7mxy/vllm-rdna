"""Audit completed observer windows, including absent/invalid telemetry."""
import json
from pathlib import Path
import re
import sys
from audit_long_decode16 import verify_j36,metric_delta
from diagnose_long_lp16 import compare

ROOT=Path(__file__).resolve().parent
tag=sys.argv[1]
if not re.fullmatch(r"register-a[0-9]+",tag):
    raise ValueError("Invalid tag")
out=ROOT/tag
report=dict(tag=tag,errors=[],diagnostic_valid=False,promoted=False)
try:
    report["production"]=verify_j36()
    rows=[json.loads((out/("focus-r"+str(i))/"131072/result.json").read_text()) for i in range(2)]
    report["self_comparison"]=compare(*rows)
    for row in rows:
        if len(row["token_ids"])!=512 or len(row["logprobs"])!=512:
            raise RuntimeError("Incomplete fixture output")
        if any(metric_delta(row,name)!=value for name,value in
               (("prompt_tokens_cached_total",0),("request_success_total",1),("num_preemptions_total",0))):
            raise RuntimeError("Invalid request/cache accounting")
    records=[json.loads(line) for path in out.glob("lp-observer-*.jsonl") for line in path.read_text().splitlines()]
    installs=[json.loads(path.read_text()) for path in out.glob("lp-observer-install-*.json")]
    report["installations"]=installs
    report["calls"]=len(records)
    report["labels"]=sorted({record["label"] for record in records})
    flat=[(record,row) for record in records for row in record["rows"]]
    report["paired_mismatch_rows"]=[dict(label=record["label"],call=record["call"],**row) for record,row in flat if not row["paired_equal"]]
    report["same_input_different_output_rows"]=[dict(label=record["label"],call=record["call"],shape=record["shape"],**row)
        for record,row in flat if row["prior_same_input_output_differs"]]
    report["shapes"]=sorted({tuple(record["shape"]) for record in records})
    report["diagnostic_valid"]=bool(installs) and {"focus-r0","focus-r1"}.issubset(report["labels"])
    if not report["diagnostic_valid"]:
        report["invalid_reason"]="No live observer coverage; A18 targeted unused legacy sampler. Actual GPU runner calls vllm.v1.worker.gpu.sample.logprob.compute_token_logprobs and a Triton top-k log-softmax kernel. Do not infer raw-logit/normalizer stability from this run."
    log=(ROOT/("lp-observer-"+tag.removeprefix("register-")+".log")).read_text()
    if "CANDIDATE_TESTS_COMPLETED" not in log or "CANDIDATE_OWNED_TREE_CLEANED" not in log:
        raise RuntimeError("Completion/cleanup missing")
except Exception as exc:
    report["errors"].append(repr(exc))
report["infrastructure_pass"]=not report["errors"]
with (ROOT/(tag+"-observer-audit.json")).open("x") as stream:
    json.dump(report,stream,indent=2)
print(json.dumps({key:report.get(key) for key in ("infrastructure_pass","errors","diagnostic_valid","calls","labels","shapes")}))
raise SystemExit(0 if report["infrastructure_pass"] else 1)
