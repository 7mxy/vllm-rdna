"""Exercise eager prefill and subsequent graph replay after allocator reclamation."""
import json
from pathlib import Path
import sys
import urllib.request

base,out=sys.argv[1],Path(sys.argv[2])
body=dict(model="dsv4-flash",messages=[dict(role="user",content="Reply READY. Padding: "+"storage "*256)],
    chat_template_kwargs=dict(thinking=False),temperature=0,seed=0,max_tokens=8,logprobs=True,top_logprobs=5)
request=urllib.request.Request(base+"/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"})
with urllib.request.urlopen(request,timeout=180) as response:
    result=json.load(response)
with (out/"cache-release-smoke.json").open("x") as stream:
    json.dump(result,stream,indent=2)
if not result.get("choices") or result["usage"]["completion_tokens"]<1:
    raise RuntimeError("Post-cache-release graph smoke failed")
print("CACHE_RELEASE_GRAPH_SMOKE passed",flush=True)
