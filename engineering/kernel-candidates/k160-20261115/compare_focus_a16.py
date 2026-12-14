"""CPU-only completed baseline self-repeat comparison; not a restoration audit."""
import json
from pathlib import Path
from diagnose_long_lp16 import compare

ROOT=Path(__file__).resolve().parent
paths={
    "a14_baseline": ROOT/"register-a14/long-decode/131072",
    "a15_candidate": ROOT/"register-a15/long-decode/131072",
    "a16_baseline_r0": ROOT/"register-a16/focus-r0/131072",
    "a16_baseline_r1": ROOT/"register-a16/focus-r1/131072",
}
rows={key:json.loads((path/"result.json").read_text()) for key,path in paths.items()}
plans={key:json.loads((path/"plan.json").read_text()) for key,path in paths.items()}
report={"comparisons":[], "caveat":"A16 is prefix-cache-off; A14/A15 are cold cache-on. This discriminates baseline consistency but does not establish a kernel-level cause or qualify promotion."}
for a,b in (("a16_baseline_r0","a16_baseline_r1"),("a14_baseline","a16_baseline_r0"),
            ("a14_baseline","a16_baseline_r1"),("a15_candidate","a16_baseline_r0"),("a15_candidate","a16_baseline_r1")):
    item=compare(rows[a],rows[b])
    item.update(a=a,b=b,identical_plans=plans[a]==plans[b])
    report["comparisons"].append(item)
with (ROOT/"LONG-131K-A16-BASELINE-SELF-COMPARISON.json").open("x") as stream:
    json.dump(report,stream,indent=2)
for item in report["comparisons"]:
    print(json.dumps({k:v for k,v in item.items() if k!="mismatches"}))
