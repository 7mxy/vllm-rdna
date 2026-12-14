"""Preserve A28 client and use import-safe helpers plus the correct request ABI."""
import hashlib
import os
from pathlib import Path

path=Path(__file__).resolve().parent/"profile_requests16.py"
if hashlib.sha256(path.read_bytes()).hexdigest()!="cad482bca4192957988ccb928266621e0ea23995f933be2f4a2c9a14d2d9c2b5":
    raise RuntimeError("Failed profiling client reference changed")
source=path.read_text()
changes=[
    ('import matched_decode','import matched_helpers16 as matched_decode\nimport threading'),
    ('base=sys.argv[1]','base=sys.argv[1]\nmatched_decode.configure(base)'),
    ('    matched_decode.MAXTOK=256\n',''),
    ('                requests=list(pool.map(lambda prompt:matched_decode.request(base,prompt,OUT),matched_decode.SETS[concurrency]))',
     '                barrier=threading.Barrier(concurrency)\n                requests=list(pool.map(lambda prompt:matched_decode.request(prompt,barrier=barrier,limit=256),matched_decode.PROMPTS[:concurrency]))'),
    ('    if not list(ARM.glob("dispatch-census-*.json")):\n        raise RuntimeError("Capture dispatch census missing")',
     '''    previous=json.loads((ROOT/"A28-PARTIAL-CENSUS-LEDGER-AND-CLIENT-FAILURE.json").read_text())
    if not previous["boot_census_valid"]:
        raise RuntimeError("Prior valid capture census unavailable")
    report["census_reused_from"]="register-a28: same unmodified J36 capture policy,24 completed descriptors, no repeat census"'''),
]
for old,new in changes:
    if source.count(old)!=1:
        raise RuntimeError("Import-safe profiling client derivation mismatch: "+old)
    source=source.replace(old,new)
if os.environ.get("DSV4_PROFILE_CLIENT_VALIDATE")=="1":
    compile(source,str(path),"exec")
    print("PROFILE_CLIENT_V2 derivation passed; no client import, network or GPU work")
    raise SystemExit(0)
exec(compile(source,str(path),"exec"),dict(__file__=str(path),__name__="__main__"))
