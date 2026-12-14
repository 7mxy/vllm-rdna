"""Localise variation using full-vocabulary hashes; retain sequence alignment caveats."""
import collections
import json
from pathlib import Path
from audit_long_decode16 import metric_delta

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"register-a19"
report=dict(workers=[],all_input_snapshots_unchanged=True,global_same_input_output_conflicts=[])
seen={}
for path in sorted(OUT.glob("lp-observer-*.jsonl")):
    calls=[json.loads(line) for line in path.read_text().splitlines()]
    by_label={label:[x for x in calls if x["label"]==label] for label in ("focus-r0","focus-r1")}
    a,b=by_label["focus-r0"],by_label["focus-r1"]
    item=dict(path=str(path),label_call_counts={key:len(value) for key,value in by_label.items()},
              signatures_equal=len(a)==len(b) and all(x["shape"]==y["shape"] and
                [r["token_ids"] for r in x["rows"]]==[r["token_ids"] for r in y["rows"]] for x,y in zip(a,b)),
              paired_mismatches=0,aligned_differences=[])
    for call in calls:
        for row in call["rows"]:
            item["paired_mismatches"]+=not row["paired_equal"]
            report["all_input_snapshots_unchanged"] &= row["input_unchanged"]
            key=(row["input_sha256"],tuple(row["token_ids"]))
            old=seen.get(key)
            if old is not None and old["output_sha256"]!=row["output_sha256"]:
                report["global_same_input_output_conflicts"].append(dict(prior=old,current=dict(path=str(path),call=call["call"],**row)))
            seen[key]=dict(path=str(path),call=call["call"],label=call["label"],shape=call["shape"],output_sha256=row["output_sha256"])
    for index,(x,y) in enumerate(zip(a,b)):
        if x["shape"]!=y["shape"]:
            continue
        for u,v in zip(x["rows"],y["rows"]):
            if u["input_sha256"]!=v["input_sha256"] or u["output_sha256"]!=v["output_sha256"]:
                item["aligned_differences"].append(dict(label_call_index=index,shape=x["shape"],row=u["row"],
                    requested_ids_equal=u["token_ids"]==v["token_ids"],requested_ids=[u["token_ids"],v["token_ids"]],
                    raw_equal=u["input_sha256"]==v["input_sha256"],logprobs_equal=u["output_sha256"]==v["output_sha256"],
                    raw_hashes=[u["input_sha256"],v["input_sha256"]],output_hashes=[u["output_sha256"],v["output_sha256"]]))
    report["workers"].append(item)
rows=[json.loads((OUT/("focus-r"+str(i))/"131072/result.json").read_text()) for i in range(2)]
report["event_chunk_sequences_equal"]=[n for _,n in rows[0]["events"]]==[n for _,n in rows[1]["events"]]
report["speculation_counters"]=[{name:metric_delta(row,name) for name in
    ("spec_decode_num_drafts_total","spec_decode_num_draft_tokens_total","spec_decode_num_accepted_tokens_total")} for row in rows]
report["api_input_ids_equal"]=rows[0]["token_ids"]==rows[1]["token_ids"]
report["interpretation"]="Stable inputs and paired normalization results rule out observed same-input normalizer variability in this instrumented run, not every possible race. Raw-logit differences require an upstream trace; do not attribute to MoE without evidence."
with (ROOT/"A19-RAW-VS-NORMALIZER-LOCALISATION.json").open("x") as stream:
    json.dump(report,stream,indent=2)
print(json.dumps(dict(all_inputs_unchanged=report["all_input_snapshots_unchanged"],global_same_input_output_conflicts=len(report["global_same_input_output_conflicts"]),
    event_chunk_sequences_equal=report["event_chunk_sequences_equal"],speculation_counters=report["speculation_counters"],workers=[dict(
        path=x["path"],label_call_counts=x["label_call_counts"],signatures_equal=x["signatures_equal"],paired_mismatches=x["paired_mismatches"],
        raw_different_rows=sum(not y["raw_equal"] for y in x["aligned_differences"]),lp_different_rows=sum(not y["logprobs_equal"] for y in x["aligned_differences"]),
        differences=x["aligned_differences"][:8]) for x in report["workers"]])))
