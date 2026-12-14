"""Bounded native-J36 diagnostic cases; do not report profiled throughput as speed."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

import matched_decode

ROOT=Path(__file__).resolve().parent
base=sys.argv[1]
OUT=Path(sys.argv[2])
OUT.mkdir(exist_ok=False)
ARM=OUT.parent
control=ARM/"profile-control.json"
report=dict(cases=[],errors=[],performance_claim=False)


def enable(label,skip,limit):
    with control.open("x") as stream:
        json.dump(dict(label=label,skip=skip,limit=limit),stream)


def disable():
    if control.exists():
        control.unlink()


try:
    for attempt in range(3):
        label="smoke"+str(attempt)
        enable(label,0,1)
        try:
            body=dict(model="dsv4-flash",messages=[dict(role="user",content="Reply READY. Diagnostic storage review padding: "+"storage "*256)],
                      chat_template_kwargs=dict(thinking=False),temperature=0,seed=0,max_tokens=8,logprobs=True,top_logprobs=5)
            request=urllib.request.Request(base+"/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"})
            with urllib.request.urlopen(request,timeout=180) as response:
                result=json.load(response)
            with (OUT/(label+".json")).open("x") as stream:
                json.dump(result,stream,indent=2)
        finally:
            disable()
        profiles=list(ARM.glob("kp-profile-pid*.json"))
        if len(profiles)==4 and all(json.loads(path.read_text())["labels"] for path in profiles):
            break
    else:
        raise RuntimeError("No four-worker live bounded-profile coverage; refusing long diagnostic")
    ledgers=list(ARM.glob("memory-ledger-*.jsonl"))
    if len(ledgers)!=4 or not all(any("allocated_bytes" in row and not row.get("error") and
        row.get("reachable_storages",{}).get("parameter_storage_bytes",0)>0 and
        row.get("reachable_storages",{}).get("kv_storage_bytes",0)>0
        for row in map(json.loads,path.read_text().splitlines())) for path in ledgers):
        raise RuntimeError("No four-worker live allocator ledger")
    if not list(ARM.glob("dispatch-census-*.json")):
        raise RuntimeError("Capture dispatch census missing")
    print("BOUNDED_PROFILE_LEDGER_CENSUS_SMOKE passed",flush=True)
    matched_decode.MAXTOK=256
    for concurrency in (1,3):
        label="steady-c"+str(concurrency)
        enable(label,8,8)
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                requests=list(pool.map(lambda prompt:matched_decode.request(base,prompt,OUT),matched_decode.SETS[concurrency]))
            with (OUT/(label+".json")).open("x") as stream:
                json.dump(dict(concurrency=concurrency,requests=requests,performance_claim=False),stream,indent=2)
            report["cases"].append(dict(label=label,concurrency=concurrency,actual_output_tokens=[row["usage"]["completion_tokens"] for row in requests]))
            print("PROFILE_CASE "+json.dumps(report["cases"][-1]),flush=True)
        finally:
            disable()
    fixture=ROOT/"long_decode16.py"
    if hashlib.sha256(fixture.read_bytes()).hexdigest()!="dbfa595c1acf2b9f5713acbefdb77f1848d88d41ffa6efa273a5478b9690ce5f":
        raise RuntimeError("Pinned native-chat fixture changed")
    source=fixture.read_text()
    if source.count("for target in (59000, 131072, 200000):")!=1 or source.count("max_tokens=512")!=2:
        raise RuntimeError("Profile prefill fixture derivation mismatch")
    source=source.replace("for target in (59000, 131072, 200000):","for target in (131072,):").replace("max_tokens=512","max_tokens=8")
    enable("prefill-131k",0,4)
    try:
        original_argv=sys.argv
        sys.argv=[str(fixture),base,str(OUT/"prefill")]
        exec(compile(source,str(fixture),"exec"),dict(__file__=str(fixture),__name__="__main__"))
    finally:
        sys.argv=original_argv
        disable()
    report["cases"].append(dict(label="prefill-131k",max_output=8,performance_claim=False))
except Exception as exc:
    report["errors"].append(repr(exc))
    raise
finally:
    disable()
    with (OUT/"lifecycle.json").open("x") as stream:
        json.dump(report,stream,indent=2)
