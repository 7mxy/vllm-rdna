"""Preserve failed diagnostic and verify invocation-owned production restoration."""
import json
from pathlib import Path
from audit_long_decode16 import verify_j36

ROOT=Path(__file__).resolve().parent
report=dict(tag="register-a20",diagnostic_valid=False,promoted=False,
    cause="Observer incorrectly restricted all LogitsProcessor heads to4096 input features; smoke also exercises the legitimate low-rank DSpark Markov bias head.",
    evidence="register-a20/server.log trace: qwen3_dspark.py:93 markov_w2 -> logits_processor._apply_head -> head_observer.py:36 shape guard",
    long_requests_run=False,production_assertions_changed=False,
    correction="Separate dimensions/weight identities in observer; bound0<K<=4096,M<=16,CPU-onlycopies,32MiBlog,4096callcap and12first-snapshotpairs. No model/kernel/batch/chunk changes.",
    production=verify_j36())
with (ROOT/"A20-OBSERVER-SMOKE-FAILURE.json").open("x") as stream:
    json.dump(report,stream,indent=2)
print("A20 diagnostic failure preserved; J36 LAN and four sealed workers verified")
