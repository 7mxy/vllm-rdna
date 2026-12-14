"""Close the observed decoder->gate->collapse->norm causal chain from CPU dumps."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"register-a25"
report=dict(workers=[],normalizer_same_input_conflicts=[],production_changed=False)


def data(info):
    result=(OUT/info["file"]).read_bytes()
    if hashlib.sha256(result).hexdigest()!=info["sha256"]:
        raise RuntimeError("Snapshot integrity failure")
    return result


def difference(a,b):
    aa,bb=data(a),data(b)
    if a["shape"]!=b["shape"] or a["dtype"]!=b["dtype"]:
        raise RuntimeError("Comparison shape/dtype differs")
    if a["dtype"]=="torch.bfloat16":
        ua,ub=np.frombuffer(aa,np.uint16),np.frombuffer(bb,np.uint16)
        fa=(ua.astype(np.uint32)<<16).view(np.float32)
        fb=(ub.astype(np.uint32)<<16).view(np.float32)
    elif a["dtype"]=="torch.float32":
        ua,ub=np.frombuffer(aa,np.uint32),np.frombuffer(bb,np.uint32)
        fa,fb=ua.view(np.float32),ub.view(np.float32)
    else:
        raise RuntimeError("Unexpected dtype")
    return dict(elements=int(ua.size),differing_elements=int(np.count_nonzero(ua!=ub)),max_abs=float(np.max(np.abs(fa-fb))))


for path in sorted(OUT.glob("hc-tail-[0-9]*.jsonl")):
    pid=path.stem.rsplit("-",1)[-1]
    heads={record["label"]:record for record in map(json.loads,path.read_text().splitlines())}
    norms={record["label"]:record for record in map(json.loads,(OUT/("hc-tail-norm-"+pid+".jsonl")).read_text().splitlines())}
    a,b=heads["focus-r0"],heads["focus-r1"]
    na,nb=norms["focus-r0"],norms["focus-r1"]
    if any(heads[label]["collapse_output_row"]["sha256"]!=norms[label]["input"]["sha256"] for label in heads):
        raise RuntimeError("Collapse-to-norm continuity mismatch")
    item=dict(pid=int(pid),hidden_row=difference(a["hidden_row"],b["hidden_row"]),
        normalized_input_row=difference(a["projection"]["normalized_row"],b["projection"]["normalized_row"]),
        full_gate_inputs_equal=a["projection"]["input"]["sha256"]==b["projection"]["input"]["sha256"],
        gate_weights_equal=a["projection"]["weight"]["sha256"]==b["projection"]["weight"]["sha256"],
        gate_original0=difference(a["projection"]["outputs"][0],b["projection"]["outputs"][0]),
        collapse_output_row=difference(a["collapse_output_row"],b["collapse_output_row"]),
        norm_input_row=difference(na["input"],nb["input"]),norm_output_row=difference(na["output"],nb["output"]),
        norm_weights_equal=na["weight"]["sha256"]==nb["weight"]["sha256"])
    if item["norm_input_row"]["differing_elements"]==0 and item["norm_weights_equal"] and item["norm_output_row"]["differing_elements"]:
        report["normalizer_same_input_conflicts"].append(pid)
    report["workers"].append(item)
with (ROOT/"A25-FINAL-TAIL-CAUSAL-CHAIN.json").open("x") as stream:
    json.dump(report,stream,indent=2)
print(json.dumps(report))
