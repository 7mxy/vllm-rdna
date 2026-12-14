"""Preserve eager-smoke observer-state failure and independently verify J36."""
import json
from pathlib import Path
from audit_long_decode16 import verify_j36

ROOT=Path(__file__).resolve().parent
report=dict(tag="register-a23",diagnostic_valid=False,long_requests_run=False,
    cause="Eager prefill layer callbacks were live. Target last-row state remained active after target return and leaked into a DSpark draft using the same decoder class at a nonzero layer index; its smaller batch cannot contain target row269.",
    evidence="register-a23/server.log stack amd/dspark.py196->decoder.forward->_dump_debug_stage(layer_input_hidden) raises row-not-present; layer-visit-PID.jsonl contains real270-row target-layer visits. CompilationMode.NONE in dump; no need to change graph settings.",
    correction="Preserve diagnostic resource guard and clear active target-row metadata in DeepseekV4Model.forward finally, before draft execution. Add CPU target-to-one-row-draft regression and model-scope live smoke proof.",
    production=verify_j36(),production_assertions_changed=False)
with (ROOT/"A23-TARGET-DRAFT-OBSERVER-SCOPE-FAILURE.json").open("x") as stream:
    json.dump(report,stream,indent=2)
print("A23 failed smoke preserved; J36 LAN/four sealed workers verified")
