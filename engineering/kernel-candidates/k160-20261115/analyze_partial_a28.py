"""Preserve A28 client-import failure while reusing valid boot census/ledger data."""
import collections
import json
from pathlib import Path
from audit_long_decode16 import verify_j36

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"register-a28"
report=dict(tag="register-a28",production=verify_j36(),runtime_profile_valid=False,
    failure="Importing matched_decode.py executed its top-level benchmarks and wrote profile-data as a JSON file before profile client mkdir; this is a client import-side-effect bug, not a model or GPU failure.",
    failure_preserved=True,census=[],ledgers=[],unprofiled_control_preserved="register-a28/profile-data",
    correction="Extract only verified helper imports/PROMPTS/function definitions via AST into an import-safe adapter; match request(prompt,barrier=None,limit=400) ABI. Do not edit original benchmark or overwrite failed evidence.")
for path in sorted(OUT.glob("dispatch-census-*.json")):
    row=json.loads(path.read_text())
    math=[]
    for op in row["ops"]:
        if any(word in op["name"] for word in ("gemm","mm.","addmm","linear")):
            math.append(op)
    report["census"].append(dict(path=str(path),num_tokens=row["num_tokens"],runnable=row["runnable"],
        graph_segments=row["graph_segments"],overflow_ops=row["overflow_ops"],error=row["error"],math_ops=math))
for path in sorted(OUT.glob("memory-ledger-*.jsonl")):
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    valid=[row for row in rows if "allocated_bytes" in row and not row.get("error")]
    errors=[dict(phase=row["phase"],error=row["error"]) for row in rows if row.get("error")]
    ready=[row for row in valid if row.get("reachable_storages",{}).get("kv_storage_bytes",0)>0]
    last=ready[-1] if ready else (valid[-1] if valid else None)
    report["ledgers"].append(dict(path=str(path),records=len(rows),valid=len(valid),errors=errors,
        minimum_driver_free_bytes=min((row["driver_free_bytes"] for row in valid),default=None),last=last))
report["boot_census_valid"]=len(report["census"])==24 and all(not row["error"] and not row["overflow_ops"] for row in report["census"])
report["boot_ledger_valid"]=len(report["ledgers"])==4 and all(row["valid"] and not row["errors"] for row in report["ledgers"])
with (ROOT/"A28-PARTIAL-CENSUS-LEDGER-AND-CLIENT-FAILURE.json").open("x") as stream:
    json.dump(report,stream,indent=2)
print(json.dumps(dict(boot_census_valid=report["boot_census_valid"],boot_ledger_valid=report["boot_ledger_valid"],
    census_first=report["census"][0] if report["census"] else None,
    ledgers=[dict(path=row["path"],records=row["records"],errors=row["errors"],min_free=row["minimum_driver_free_bytes"],
        last=None if row["last"] is None else {key:row["last"].get(key) for key in
            ("phase","allocated_bytes","reserved_bytes","driver_free_bytes","allocator_pools","reachable_storages","unattributed_torch_allocated_bytes")}) for row in report["ledgers"]])))
