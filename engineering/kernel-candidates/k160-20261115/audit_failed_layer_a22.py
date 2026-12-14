"""Preserve coverage failure, verify restoration and precheck eager smoke size."""
import json
from pathlib import Path
import urllib.request
from audit_long_decode16 import verify_j36

ROOT=Path(__file__).resolve().parent
text="Reply exactly READY.\nDiagnostic padding: "+"storage "*256
request=urllib.request.Request("http://gitea.invalid/tokenize",json.dumps(dict(model="dsv4-flash",prompt=text,add_special_tokens=True)).encode(),{"Content-Type":"application/json"})
with urllib.request.urlopen(request,timeout=30) as response:
    tokens=json.load(response)["tokens"]
if not 32<=len(tokens)<=480:
    raise RuntimeError("Eager smoke token budget invalid")
report=dict(tag="register-a22",diagnostic_valid=False,long_requests_run=False,
    cause="Layer import installation present but no live layer-stage rows during tiny smoke; exact bypass cause not established. Small graph-replayed forwards can bypass Python callbacks.",
    correction="Use256-word eager-sized smoke without changing capture sizes or graph settings; add bounded per-label/layer Python-forward visit metadata.",
    production=verify_j36(),eager_smoke_plain_tokens=len(tokens),eager_smoke_plain_budget=[32,480],
    graph_capture_sizes_unchanged=[1,2,4,8,12,16],production_assertions_changed=False)
with (ROOT/"A22-LAYER-SMOKE-COVERAGE-FAILURE.json").open("x") as stream:
    json.dump(report,stream,indent=2)
print(json.dumps(dict(production_restored=True,eager_smoke_plain_tokens=len(tokens),diagnostic_valid=False)))
