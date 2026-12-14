"""Quantify exact FP32 trajectory differences without weakening any gate."""
import json
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parent


def bits(value):
    return struct.unpack("!I",struct.pack("!f",value))[0]


def compare(a,b):
    mismatches = []
    for pos,(x,y) in enumerate(zip(a["logprobs"],b["logprobs"])):
        pairs = [("generated",x,y)] + [("top"+str(i),u,v) for i,(u,v) in
            enumerate(zip(x.get("top_logprobs",[]),y.get("top_logprobs",[])))]
        for slot,u,v in pairs:
            if u["token"] != v["token"] or u.get("bytes") != v.get("bytes") or bits(u["logprob"]) != bits(v["logprob"]):
                mismatches.append(dict(position=pos,slot=slot,token_a=u["token"],token_b=v["token"],
                    logprob_a=u["logprob"],logprob_b=v["logprob"],
                    fp32_a=hex(bits(u["logprob"])),fp32_b=hex(bits(v["logprob"])),
                    absolute_difference=abs(u["logprob"]-v["logprob"])))
    return dict(ids_equal=a["token_ids"] == b["token_ids"], positions=[len(a["logprobs"]),len(b["logprobs"])],
                mismatched_positions=sorted({x["position"] for x in mismatches}),
                mismatched_values=len(mismatches), max_abs_difference=max((x["absolute_difference"] for x in mismatches),default=0),
                mismatches=mismatches)


if __name__ == "__main__":
    a,b = [json.loads((ROOT/tag/"long-decode/131072/result.json").read_text()) for tag in ("register-a14","register-a15")]
    report=compare(a,b)
    report["verdict"]="Exact long-trajectory LP/top5 gate failed at131K; promotion withheld pending discriminating same-input baseline/candidate repeats. Equal IDs are not sufficient."
    with (ROOT/"LONG-131K-LP-DIFFERENCE-20261116.json").open("x") as stream:
        json.dump(report,stream,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k!="mismatches"}))
