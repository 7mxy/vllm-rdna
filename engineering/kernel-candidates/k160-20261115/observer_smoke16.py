"""Require live observer records before spending time on a long diagnostic."""
import json
from pathlib import Path
import sys
import urllib.request

base,out=sys.argv[1],Path(sys.argv[2])
control=out/"logprob-observer-control.txt"
with control.open("x") as stream:
    stream.write("smoke")
try:
    body=dict(model="dsv4-flash",messages=[dict(role="user",content="Reply exactly READY.")],
              chat_template_kwargs=dict(thinking=False),temperature=0,seed=0,max_tokens=8,
              logprobs=True,top_logprobs=5)
    request=urllib.request.Request(base+"/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"})
    with urllib.request.urlopen(request,timeout=120) as response:
        result=json.load(response)
    with (out/"observer-smoke-result.json").open("x") as stream:
        json.dump(result,stream,indent=2)
    records=list(out.glob("lp-observer-*.jsonl"))
    if not records or not any(path.stat().st_size for path in records):
        raise RuntimeError("No active-runner observer records; refusing long probes")
    print("LP_OBSERVER_LIVE_SMOKE passed",flush=True)
finally:
    if control.exists() and control.read_text()=="smoke":
        control.unlink()
