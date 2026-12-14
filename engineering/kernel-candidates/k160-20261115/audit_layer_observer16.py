"""Audit8-token prefill diagnostics and localise first differing captured stage."""
import hashlib
import json
from pathlib import Path
import re
import sys
import numpy as np
from audit_long_decode16 import verify_j36,metric_delta
from diagnose_long_lp16 import compare

ROOT=Path(__file__).resolve().parent
tag=sys.argv[1]
if not re.fullmatch(r"register-a[0-9]+",tag):
    raise ValueError("Invalid evidence tag")
OUT=ROOT/tag
report=dict(tag=tag,errors=[],workers=[],promoted=False,
            purpose="Last-prefill-token causal trace, not sustained decode or performance evidence")


def decode(data,dtype):
    if dtype=="torch.bfloat16":
        raw=np.frombuffer(data,dtype=np.uint16)
        return raw,(raw.astype(np.uint32)<<16).view(np.float32)
    if dtype=="torch.float32":
        raw=np.frombuffer(data,dtype=np.uint32)
        return raw,raw.view(np.float32)
    if dtype=="torch.float16":
        raw=np.frombuffer(data,dtype=np.uint16)
        return raw,raw.view(np.float16).astype(np.float32)
    raise RuntimeError("Unhandled stage dtype "+dtype)


try:
    report["production"]=verify_j36()
    folders=[OUT/("focus-r"+str(i))/"131072" for i in range(2)]
    plans=[json.loads((folder/"plan.json").read_text()) for folder in folders]
    rows=[json.loads((folder/"result.json").read_text()) for folder in folders]
    if plans[0]!=plans[1]:
        raise RuntimeError("Request plans differ")
    for row in rows:
        if row["usage"]["prompt_tokens"]!=130843 or row["usage"]["completion_tokens"]!=8 or len(row["token_ids"])!=8 or len(row["logprobs"])!=8 or sum(n for _,n in row["events"])!=8:
            raise RuntimeError("Prefill diagnostic token accounting invalid")
        if any(metric_delta(row,name)!=value for name,value in
               (("prompt_tokens_cached_total",0),("request_success_total",1),("num_preemptions_total",0))):
            raise RuntimeError("Prefill diagnostic cache/request accounting invalid")
    report["api_self_comparison"]=compare(*rows)
    paths=sorted(OUT.glob("layer-observer-*.jsonl"))
    if len(paths)!=4:
        raise RuntimeError("Four live layer-stage worker records required")
    for path in paths:
        pid=path.stem.rsplit("-",1)[-1]
        records=[json.loads(line) for line in path.read_text().splitlines()]
        labels={label:[x for x in records if x["label"]==label] for label in ("focus-r0","focus-r1")}
        if not all(labels.values()):
            raise RuntimeError("Missing final-prefill coverage for "+pid)
        keyed=[{(x["layer"],x["stage"]):x for x in labels[label]} for label in labels]
        if len(keyed[0])!=len(labels["focus-r0"]) or len(keyed[1])!=len(labels["focus-r1"]) or keyed[0].keys()!=keyed[1].keys():
            raise RuntimeError("Stage coverage differs/duplicates for "+pid)
        if not (OUT/("layer-model-boundary-install-"+pid+".json")).exists():
            raise RuntimeError("Model-scope installation missing")
        returns=[json.loads(line) for line in (OUT/("layer-model-return-"+pid+".jsonl")).read_text().splitlines()]
        if not {"focus-r0","focus-r1"}.issubset({x["label"] for x in returns if x["target_scope_closed"]}):
            raise RuntimeError("Target scope closure missing")
        blob=path.with_suffix(".bin")
        contents={}
        with blob.open("rb") as stream:
            for record in records:
                if record["offset"]<0 or record["offset"]+record["nbytes"]>blob.stat().st_size:
                    raise RuntimeError("Blob offset invalid")
                stream.seek(record["offset"])
                data=stream.read(record["nbytes"])
                if hashlib.sha256(data).hexdigest()!=record["sha256"]:
                    raise RuntimeError("Blob integrity mismatch")
                if record["label"] in labels:
                    if record["position"]!=130842:
                        raise RuntimeError("Captured wrong logical position")
                    contents[(record["label"],record["layer"],record["stage"])]=data
        differences=[]
        for a in labels["focus-r0"]:
            b=keyed[1][(a["layer"],a["stage"])]
            if a["full_shape"]!=b["full_shape"] or a["row"]!=b["row"] or a["dtype"]!=b["dtype"]:
                raise RuntimeError("Stage shape/row/dtype alignment mismatch")
            if a["sha256"]==b["sha256"]:
                continue
            ua,fa=decode(contents[("focus-r0",a["layer"],a["stage"])],a["dtype"])
            ub,fb=decode(contents[("focus-r1",b["layer"],b["stage"])],b["dtype"])
            differences.append(dict(layer=a["layer"],stage=a["stage"],dtype=a["dtype"],selected_shape=a["selected_shape"],
                differing_elements=int(np.count_nonzero(ua!=ub)),elements=int(ua.size),
                max_abs_difference=float(np.max(np.abs(fa-fb))),offsets=[a["offset"],b["offset"]]))
        report["workers"].append(dict(pid=int(pid),layers=sorted({x["layer"] for x in labels["focus-r0"]}),
            stages_per_label=len(labels["focus-r0"]),stage_names=list(dict.fromkeys(x["stage"] for x in labels["focus-r0"])),
            first_difference=differences[0] if differences else None,differences=differences,
            blob_bytes=blob.stat().st_size,scope_returns=returns))
    log=(ROOT/("lp-observer-"+tag.removeprefix("register-")+".log")).read_text()
    if not all(text in log for text in ("LAYER_TARGET_SCOPE_SMOKE passed","CANDIDATE_TESTS_COMPLETED","CANDIDATE_OWNED_TREE_CLEANED")):
        raise RuntimeError("Smoke/completion/cleanup proof missing")
except Exception as exc:
    report["errors"].append(repr(exc))
report["infrastructure_pass"]=not report["errors"]
with (ROOT/(tag+"-layer-first-divergence-audit.json")).open("x") as stream:
    json.dump(report,stream,indent=2)
print(json.dumps(dict(infrastructure_pass=report["infrastructure_pass"],errors=report["errors"],
    api_comparison={key:value for key,value in report.get("api_self_comparison",{}).items() if key!="mismatches"},
    workers=[{key:value for key,value in worker.items() if key not in ("differences","scope_returns")} for worker in report["workers"]])))
raise SystemExit(0 if report["infrastructure_pass"] else 1)
