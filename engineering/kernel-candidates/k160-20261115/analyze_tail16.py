"""CPU-only same-input HC-head SGEMM evidence, usable on completed labels."""
import hashlib
import json
from pathlib import Path
import re
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
tag,label=sys.argv[1:3]
if not re.fullmatch(r"register-a[0-9]+",tag) or label not in ("smoke","focus-r0","focus-r1"):
    raise ValueError("Invalid evidence selection")
OUT=ROOT/tag
report=dict(tag=tag,label=label,workers=[],production_math_replaced=False,promoted=False,
    root_localisation="Original final HC-head FP32 F.linear projection is not bitwise repeatable on identical input tensors; low-level backend scheduling/atomic mechanism still requires isolated confirmation.")


def read_tensor(info):
    data=(OUT/info["file"]).read_bytes()
    if len(data)!=info["nbytes"] or hashlib.sha256(data).hexdigest()!=info["sha256"]:
        raise RuntimeError("Snapshot integrity failure: "+info["file"])
    return np.frombuffer(data,dtype=np.float32).reshape(info["shape"])


paths=sorted(OUT.glob("hc-tail-[0-9]*.jsonl"))
if len(paths)!=4:
    raise RuntimeError("Four live workers required")
for path in paths:
    matches=[json.loads(line) for line in path.read_text().splitlines() if json.loads(line)["label"]==label]
    if len(matches)!=1:
        raise RuntimeError("One completed tail observation per worker/label required")
    record=matches[0]
    projection=record["projection"]
    read_tensor(projection["input"])
    read_tensor(projection["weight"])
    outputs=[read_tensor(info) for info in projection["outputs"]]
    if not projection["input_unchanged"] or not record["hidden_input_unchanged"]:
        raise RuntimeError("Projection/hidden input changed during diagnostic")
    pairs=[]
    for i,j in ((0,1),(0,2),(1,2)):
        a,b=outputs[i],outputs[j]
        pairs.append(dict(pair=[i,j],differing_values=int(np.count_nonzero(a.view(np.uint32)!=b.view(np.uint32))),
            total_values=int(a.size),max_abs_difference=float(np.max(np.abs(a-b))),
            selected_row_values=[a[record["row"]].tolist(),b[record["row"]].tolist()],
            selected_row_differing_values=int(np.count_nonzero(a[record["row"]].view(np.uint32)!=b[record["row"]].view(np.uint32)))))
    report["workers"].append(dict(pid=int(path.stem.rsplit("-",1)[-1]),input_shape=projection["input"]["shape"],
        weight_shape=projection["weight"]["shape"],input_sha256=projection["input"]["sha256"],weight_sha256=projection["weight"]["sha256"],
        output_sha256=[info["sha256"] for info in projection["outputs"]],paired_exact=projection["paired_exact"],pairs=pairs))
report["all_workers_reproduce"]=all(not item["paired_exact"] for item in report["workers"])
report["all_worker_weights_identical"]=len({item["weight_sha256"] for item in report["workers"]})==1
with (ROOT/(tag+"-tail-"+label+"-localisation.json")).open("x") as stream:
    json.dump(report,stream,indent=2)
print(json.dumps(report))
