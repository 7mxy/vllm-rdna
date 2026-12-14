"""Reseal only the soft/hard resource-pair correction after its CPU regressions."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
HERE=ROOT/"worktree/j46"
allowed={HERE/"resource_preflight.py",HERE/"test_resources.py"}
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
validation=json.loads((ROOT/"resource-validation.json").read_text())
assert validation["passed"] and validation["tests"]==11
for path,digest in validation["source_sha256"].items(): assert sha(Path(path))==digest
rows=[]
for line in (ROOT/"J46-INSTRUMENTATION.sha256").read_text().splitlines():
    digest,name=line.split(None,1); path=Path(name.strip())
    if path not in allowed: assert sha(path)==digest
    rows.append(f"{sha(path)}  {path}\n")
(ROOT/"J46-INSTRUMENTATION.sha256").write_text("".join(rows))
print("RESOURCE_PAIR_PREFLIGHT_RESEALED; ALL_OTHER_PINS_UNCHANGED")
