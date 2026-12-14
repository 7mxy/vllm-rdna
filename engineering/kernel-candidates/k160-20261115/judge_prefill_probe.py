"""Stop an unhelpful experiment before long qualification; never relax numerical gates."""
import json
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parent
tag=sys.argv[1]
if not re.fullmatch(r"register-a[0-9]+",tag):
    raise ValueError("Invalid probe tag")
control=ROOT/"j36-prefill-control-20261116"
candidate=ROOT/tag/"probe"


def read_one(directory,count):
    paths=list(directory.glob(f"*-prefill-{count}.json"))
    if len(paths)!=1:
        raise RuntimeError("Probe artifact missing/ambiguous: "+str(directory))
    return json.loads(paths[0].read_text())


def delta(row,name):
    p=r"^vllm:"+name+r"\{[^}]*\} ([0-9.e+]+)$"
    return sum(map(float,re.findall(p,row["metrics_after"],re.M)))-sum(map(float,re.findall(p,row["metrics_before"],re.M)))


rows=[]
for count in (8192,32768,59000):
    a,b=read_one(control,count),read_one(candidate,count)
    valid=a["prompt_ids_sha256"]==b["prompt_ids_sha256"] and all(
        delta(value,"prompt_tokens_cached_total")==0 and delta(value,"request_success_total")==1
        and delta(value,"num_preemptions_total")==0 for value in (a,b))
    rows.append(dict(tokens=count,valid=valid,control_tok_s=a["prefill_tok_s"],candidate_tok_s=b["prefill_tok_s"],
        ratio=b["prefill_tok_s"]/a["prefill_tok_s"],raw_output_equal=a["output"]==b["output"]))
mean_ratio=sum(row["ratio"] for row in rows if row["tokens"]!=8192)/2
passed=all(row["valid"] for row in rows) and mean_ratio>=1.05
report=dict(pass_probe=passed,rows=rows,mean_32k_59k_ratio=mean_ratio,
    caveat="Single short probe; a pass allows correctness qualification, not production deployment or a final speedup claim.")
(ROOT/tag/"prefill-probe-verdict.json").write_text(json.dumps(report,indent=2))
print("PREFILL_PROBE "+json.dumps(report),flush=True)
if not passed:
    raise RuntimeError("No valid>=5%probe benefit; preserve data and restore production before the next discriminating experiment")
