"""Localise drift at the head boundary without assuming speculative alignment."""
import collections
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
tag=sys.argv[1]
OUT=ROOT/tag
report=dict(tag=tag,workers=[],same_input_projection_conflicts=[],all_inputs_unchanged=True,
            caveat="Compare first head calls and identical-input keys. Unequal speculative schedules invalidate naive later call-index alignment.")


def snapshot_difference(a,b,dtype):
    if dtype=="torch.bfloat16":
        aa=np.frombuffer(a,dtype=np.uint16)
        bb=np.frombuffer(b,dtype=np.uint16)
        fa=(aa.astype(np.uint32)<<16).view(np.float32)
        fb=(bb.astype(np.uint32)<<16).view(np.float32)
    elif dtype=="torch.float32":
        aa=np.frombuffer(a,dtype=np.uint32)
        bb=np.frombuffer(b,dtype=np.uint32)
        fa=aa.view(np.float32)
        fb=bb.view(np.float32)
    else:
        raise RuntimeError("Unhandled snapshot dtype "+dtype)
    if aa.shape!=bb.shape:
        return dict(comparable=False,element_counts=[aa.size,bb.size])
    return dict(comparable=True,elements=aa.size,differing_elements=int(np.count_nonzero(aa!=bb)),
                max_abs_difference=float(np.max(np.abs(fa-fb))))


for path in sorted(OUT.glob("head-observer-*.jsonl")):
    calls=[json.loads(line) for line in path.read_text().splitlines()]
    grouped=collections.defaultdict(lambda:collections.defaultdict(list))
    seen={}
    for call in calls:
        identity=(call["head_key"],call["weight_ptr"],tuple(call["weight_shape"]))
        grouped[identity][call["label"]].append(call)
        for row in call["rows"]:
            report["all_inputs_unchanged"] &= row["input_unchanged"]
            key=(identity,row["hidden_sha256"],call["input_dtype"])
            old=seen.get(key)
            current=dict(path=str(path),label=call["label"],call=call["call"],input_shape=call["input_shape"],
                         output_shape=call["output_shape"],row=row["row"],projection_sha256=row["projection_sha256"])
            if old is not None and old["projection_sha256"]!=row["projection_sha256"]:
                report["same_input_projection_conflicts"].append(dict(prior=old,current=current,hidden_sha256=row["hidden_sha256"]))
            seen[key]=current
    item=dict(path=str(path),calls=len(calls),heads=[])
    for identity,labels in grouped.items():
        if "focus-r0" not in labels or "focus-r1" not in labels:
            continue
        a,b=labels["focus-r0"],labels["focus-r1"]
        first_a,first_b=a[0],b[0]
        first=dict(shapes_equal=first_a["input_shape"]==first_b["input_shape"],
                   hidden_row_hashes_equal=[x["hidden_sha256"] for x in first_a["rows"]]==[x["hidden_sha256"] for x in first_b["rows"]],
                   projection_row_hashes_equal=[x["projection_sha256"] for x in first_a["rows"]]==[x["projection_sha256"] for x in first_b["rows"]])
        if first_a["snapshots"] and first_b["snapshots"]:
            for suffix,dtype in (("input",first_a["input_dtype"]),("projection",first_a["output_dtype"])):
                aa=(OUT/(first_a["snapshots"][0]+"-"+suffix+".bin")).read_bytes()
                bb=(OUT/(first_b["snapshots"][0]+"-"+suffix+".bin")).read_bytes()
                first[suffix+"_snapshot_difference"]=snapshot_difference(aa,bb,dtype)
        item["heads"].append(dict(head_key=identity[0],weight_ptr=identity[1],weight_shape=identity[2],
            role=first_a.get("projection_role"),label_call_counts={key:len(value) for key,value in labels.items()},
            first_call=first,aligned_shape_sequences_equal=[x["input_shape"] for x in a]==[x["input_shape"] for x in b]))
    report["workers"].append(item)
report["interpretation"]="Identical hidden-state rows with different local projections implicate projection execution; differing first target hidden-state rows localise the issue earlier in the model. No conflicts are not proof of global determinism."
with (ROOT/(tag+"-head-boundary-localisation.json")).open("x") as stream:
    json.dump(report,stream,indent=2)
print(json.dumps(dict(all_inputs_unchanged=report["all_inputs_unchanged"],same_input_projection_conflicts=len(report["same_input_projection_conflicts"]),workers=report["workers"])))
