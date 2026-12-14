"""Retain both tail runs against one fresh old-policy control; no additive gains."""
import json
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parent
reports=[json.loads((ROOT/(tag+"-vs-register-a34-prefill-audit.json")).read_text()) for tag in ("register-a33","register-a35")]
if not all(report["passed"] for report in reports):
    raise RuntimeError("Both bracket comparisons must be qualified")
summary=dict(control="register-a34",candidates=["register-a33","register-a35"],comparisons=[],production_promoted=False,
    caveat="Incremental tail policy versus old18-key candidate only; do not add this to historical gains or call it the direct current-production improvement.")
for rows in zip(*(report["comparisons"] for report in reports)):
    if rows[0]["prompt_tokens"]!=rows[1]["prompt_tokens"] or rows[0]["baseline_tok_s"]!=rows[1]["baseline_tok_s"]:
        raise RuntimeError("Unmatched control rows")
    ratios=[row["ratio"] for row in rows]
    summary["comparisons"].append(dict(prompt_tokens=rows[0]["prompt_tokens"],control_tok_s=rows[0]["baseline_tok_s"],
        candidate_tok_s=[row["candidate_tok_s"] for row in rows],ratios=ratios,
        minimum_gain_pct=100*(min(ratios)-1),maximum_gain_pct=100*(max(ratios)-1),
        mean_gain_pct=100*(statistics.mean(ratios)-1)))
with (ROOT/"TAIL-INCREMENT-A33-A34-A35.json").open("x") as stream:
    json.dump(summary,stream,indent=2)
print(json.dumps(summary))
