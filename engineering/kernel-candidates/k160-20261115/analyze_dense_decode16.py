"""CPU-only decode variance and actual-input proof analysis; retain every run."""
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parent
report = {"runs": [], "candidate_worker_proofs": {}}
reference = json.loads((ROOT/"register-a11/matched-decode.json").read_text())
for tag in ("register-a10", "register-a11", "register-a12"):
    data = json.loads((ROOT/tag/"matched-decode.json").read_text())
    for run in data["runs"]:
        base = next(x for x in reference["runs"] if x["concurrency"] == run["concurrency"])
        acceptance = run["acceptance_delta"]
        row = {k: run[k] for k in ("concurrency", "aggregate_wall_tok_s", "mean_request_decode_tok_s",
                                   "steady_overlap", "uncontaminated_request_accounting")}
        row.update(tag=tag, acceptance=acceptance, requests=[])
        for request, old in zip(run["requests"], base["requests"]):
            gaps = [b[0]-a[0] for a,b in zip(request["events"],request["events"][1:])]
            row["requests"].append(dict(prompt=request["prompt"],
                token_ids_sha256=hashlib.sha256(json.dumps(request["token_ids"]).encode()).hexdigest(),
                ids_equal_baseline=request["token_ids"] == old["token_ids"],
                completion_tokens=request["usage"]["completion_tokens"], decode_tok_s=request["decode_tok_s"],
                event_count=len(request["events"]), median_event_gap_s=statistics.median(gaps),
                max_event_gap_s=max(gaps), gaps_over_200ms=sum(x>.2 for x in gaps),
                finish=request["finish"]))
        report["runs"].append(row)
    if tag != "register-a11":
        proofs = [json.loads(p.read_text()) for p in (ROOT/tag).glob("dense-2d-*.json")]
        active = [x for x in proofs if x["selected"] and x["checked"]]
        passed = len(active) == 4 and all(x["sha256"] == "0037d6c2c88b8f17ad75de79dcf66c04c8b6d74276f0300d7ba4d6992352a418"
                                         and not x["mismatches"] for x in active)
        report["candidate_worker_proofs"][tag] = dict(passed=passed, workers=active)
report["interpretation"] = "Keep c3 A12 slowdown and first synthetic outlier. Acceptance, token trajectories and event gaps are diagnostic, not proof of a causal mechanism. A post-baseline and focused repetitions are required."
with (ROOT/"DENSE-DECODE-VARIANCE-20261116.json").open("x") as stream:
    json.dump(report, stream, indent=2)
for row in report["runs"]:
    print(json.dumps(dict(tag=row["tag"], concurrency=row["concurrency"],
                         rate=row["steady_overlap"] or row["mean_request_decode_tok_s"],
                         all_ids_equal_baseline=all(x["ids_equal_baseline"] for x in row["requests"]),
                         events=[x["event_count"] for x in row["requests"]],
                         max_gaps=[x["max_event_gap_s"] for x in row["requests"]], acceptance=row["acceptance"])))
print(json.dumps(dict(actual_input_proofs={k:v["passed"] for k,v in report["candidate_worker_proofs"].items()})))
