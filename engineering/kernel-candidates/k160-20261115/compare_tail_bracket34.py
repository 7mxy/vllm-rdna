"""Strict-policy incremental comparison using the correct tail/full log paths."""
from pathlib import Path
from audit_long_decode16 import verify_j36

ROOT=Path(__file__).resolve().parent
restored=verify_j36()
path=ROOT/"audit_prefill_bracket.py"
source=path.read_text()
old='"prefill-full-window.log" if tag == "register-a10" else "prefill-bracket-"+tag.removeprefix("register-")+".log"'
new='"dense-tail-model-a33.log" if tag == "register-a33" else ("prefill-full-window.log" if tag == "register-a10" else "prefill-bracket-"+tag.removeprefix("register-")+".log")'
if source.count(old)!=1:
    raise RuntimeError("Tail comparison log-path derivation mismatch")
source=source.replace(old,new)
old='    for size in (8192, 32768, 59000, 131072, 200000):'
new='''    report["strict_production_restoration"]=_strict_restore
    for tag in (baseline,candidate):
        expected_policy="3fdf7cc14415bd6b7c95b620f82d0142c010782e756730118603e128c24f5ba6" if tag in ("register-a33","register-a35") else "69bb4b436f56d718b1da065543fdc6d06427f5fee09122d817528b6bd4738cb0"
        dense=[load(p) for p in (ROOT/tag).glob("dense-2d-*.json")]
        dense=[row for row in dense if row["selected"] and row["checked"]]
        require(len(dense)==4 and all(not row["mismatches"] and row["policy_sha256"]==expected_policy and row["sha256"]=="0037d6c2c88b8f17ad75de79dcf66c04c8b6d74276f0300d7ba4d6992352a418" for row in dense),"Dense policy/runtime proof mismatch: "+tag)
        report["finished_arm_checks"][tag]["dense_policy_sha256"]=expected_policy
    for size in (8192, 32768, 59000, 131072, 200000):'''
if source.count(old)!=1:
    raise RuntimeError("Strict policy comparison derivation mismatch")
source=source.replace(old,new)
exec(compile(source,str(path),"exec"),dict(__file__=str(path),__name__="__main__",_strict_restore=restored))
