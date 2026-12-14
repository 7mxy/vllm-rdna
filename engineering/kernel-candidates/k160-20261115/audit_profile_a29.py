"""Audit completed bounded measurements and independently restored production."""
import json
from pathlib import Path
from audit_long_decode16 import verify_j36

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"register-a29"
report=dict(production=verify_j36(),errors=[],performance_claim=False,
    limits="Captured decode components were not individually attributed by high-level callbacks; missing spans are not zero cost.")
try:
    lifecycle=json.loads((OUT/"profile-data/lifecycle.json").read_text())
    if lifecycle["errors"] or len(lifecycle["cases"])!=3 or (OUT/"profile-control.json").exists():
        raise RuntimeError("Incomplete client lifecycle or leaked profile control")
    for concurrency in (1,3):
        row=json.loads((OUT/"profile-data"/("steady-c"+str(concurrency)+".json")).read_text())
        if len(row["requests"])!=concurrency or any(len(request["token_ids"])!=request["usage"]["completion_tokens"] or
            sum(n for _,n in request["events"])!=request["usage"]["completion_tokens"] for request in row["requests"]):
            raise RuntimeError("Incomplete decode IDs or event accounting")
    prefill=json.loads((OUT/"profile-data/prefill/131072/result.json").read_text())
    if prefill["usage"]["prompt_tokens"]!=130843 or prefill["usage"]["completion_tokens"]!=8 or len(prefill["token_ids"])!=8:
        raise RuntimeError("Prefill diagnostic context/accounting mismatch")
    profiles=[json.loads(path.read_text()) for path in OUT.glob("kp-profile-pid*.json")]
    if len(profiles)!=4 or any(row["admitted"]!=dict(smoke0=1,**{"steady-c1":8,"steady-c3":8,"prefill-131k":4}) or
       row["spans_omitted"] or row["memory_admission_refusals"] or row["replay_groups_max"]!=32 or row["event_span_limit"]!=128 for row in profiles):
        raise RuntimeError("Bounded measurement worker coverage invalid")
    ledgers=[[json.loads(line) for line in path.read_text().splitlines()] for path in OUT.glob("memory-ledger-*.jsonl")]
    if len(ledgers)!=4 or any(row.get("error") for ledger in ledgers for row in ledger):
        raise RuntimeError("Memory ledger worker/error mismatch")
    proof=json.loads((OUT/"profile-actual-worker-proof.json").read_text())
    if len(proof)!=4 or any(row["flags"]["DSV4_HC_HEAD_DETERMINISTIC"]!="0" or row["flags"]["DSV4_KP_DENSE_2D"]!="0" for row in proof):
        raise RuntimeError("Profiling altered numerical/optimisation policy")
    log=(ROOT/"profile-ledger-a29.log").read_text()
    if not all(text in log for text in ("BOUNDED_PROFILE_LEDGER_CENSUS_SMOKE passed","CANDIDATE_TESTS_COMPLETED","CANDIDATE_OWNED_TREE_CLEANED")):
        raise RuntimeError("Smoke or cleanup completion missing")
    report.update(lifecycle=lifecycle,worker_proof=proof,peak_step_events=[row["peak_step_events"] for row in profiles],
        measurements_recovered=True,census_reused_from="register-a28")
except Exception as exc:
    report["errors"].append(repr(exc))
report["passed"]=not report["errors"]
with (ROOT/"A29-PROFILE-RESTORATION-AUDIT.json").open("x") as stream:
    json.dump(report,stream,indent=2)
print(json.dumps(dict(passed=report["passed"],errors=report["errors"],peak_step_events=report.get("peak_step_events"))))
raise SystemExit(0 if report["passed"] else 1)
