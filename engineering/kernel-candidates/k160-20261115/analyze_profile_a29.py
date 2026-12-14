"""Analyse completed measurements only; a separate audit verifies live restoration."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"register-a29"
report=dict(workers=[],ledgers=[],performance_claim=False,restoration_verified_by_this_script=False,
    interpretation="Inclusive category timings sampled on different steps are not additive. GPU event intervals can include host launch gaps. Missing category spans do not prove absent or cheap work. Replay group kinds are heuristic; segment inventories are authoritative.")
for path in sorted(OUT.glob("kp-profile-pid*.json")):
    raw=json.loads(path.read_text())
    samples=[]
    for label,ops in raw["labels"].items():
        step=ops.get("step",{})
        count=step.get("steps",0)
        if not count:
            continue
        named=[]
        for name,value in ops.items():
            if name=="step" or name.startswith(("seg","replay.")):
                continue
            named.append(dict(name=name,calls=value["calls"],steps=value["steps"],
                gpu_ms_per_step=value["gpu_ms"]/value["steps"],host_ms_per_step=value["host_ms"]/value["steps"],
                gpu_ms_per_call=value["gpu_ms"]/value["calls"]))
        samples.append(dict(label=label,steps=count,step_gpu_ms=step["gpu_ms"]/count,step_host_ms=step["host_ms"]/count,
            selected_spans=named,replay_total=ops.get("replay.total"),
            no_selected_span_observed=not named and "focus=replay_only" not in label))
    report["workers"].append(dict(path=str(path),flushes=raw["flushes"],admitted=raw["admitted"],
        spans_omitted=raw["spans_omitted"],peak_step_events=raw["peak_step_events"],
        memory_refusals=raw.get("memory_admission_refusals"),segment_inventories=raw["segment_inventories"],samples=samples))
for path in sorted(OUT.glob("memory-ledger-*.jsonl")):
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    valid=[row for row in rows if "allocated_bytes" in row and not row.get("error")]
    report["ledgers"].append(dict(path=str(path),records=len(rows),errors=[row for row in rows if row.get("error")],
        minimum_driver_free_bytes=min((row["driver_free_bytes"] for row in valid),default=None),
        maximum_allocated_bytes=max((row["allocated_bytes"] for row in valid),default=None),
        maximum_reserved_bytes=max((row["reserved_bytes"] for row in valid),default=None),
        post_profile=next((row for row in reversed(valid) if row["phase"].startswith("profiled-step:")),None)))
report["client_lifecycle"]=json.loads((OUT/"profile-data/lifecycle.json").read_text())
with (ROOT/"A29-DIAGNOSTIC-PROFILE-ANALYSIS.json").open("x") as stream:
    json.dump(report,stream,indent=2)
for worker in report["workers"]:
    print(json.dumps(dict(path=worker["path"],flushes=worker["flushes"],admitted=worker["admitted"],
        spans_omitted=worker["spans_omitted"],peak_step_events=worker["peak_step_events"],memory_refusals=worker["memory_refusals"],
        samples=[sample for sample in worker["samples"] if not sample["label"].startswith("smoke")])))
print(json.dumps(dict(ledgers=[{key:value for key,value in row.items() if key!="post_profile"} for row in report["ledgers"]])))
