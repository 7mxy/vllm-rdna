"""Experimental reference study only: native deterministic HC head, J36 otherwise.

No production promotion or old-reference gate substitution is authorised by
this window. Test whether the identified cause explains full-trajectory drift.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument("tag")
parser.add_argument("--prepare-only",action="store_true")
args=parser.parse_args()
if not re.fullmatch(r"register-a[0-9]+",args.tag):
    raise ValueError("Invalid owned tag")
base=ROOT/"model_window.py"
expected="119fd284619b47b7d5811b8bc18993f95010244842f291aafd9472786348387e"
if hashlib.sha256(base.read_bytes()).hexdigest()!=expected:
    raise RuntimeError("Authoritative model window changed")
source=base.read_text()
start=source.index('        if options.suite == "prefill":')
end=source.index('        markers = ',start)
tests='''        subprocess.run([VENV,"-B",str(ROOT/"prefill_warmup.py"),"http://127.0.0.1:18321",str(OUT/"warmup"),TAG],check=True,timeout=300)
        for repeat in range(2):
            subprocess.run([VENV,"-B",str(ROOT/"long_decode_focus16.py"),"http://127.0.0.1:18321",str(OUT/("focus-r"+str(repeat)))],check=True,timeout=1200)
        head_markers=[json.loads(path.read_text()) for path in OUT.glob("hc-head-deterministic-*.json")]
        if len([x for x in head_markers if x["calls"]])!=4 or any(x["errors"] or x["calls"]!=x["flag_restored"] for x in head_markers):
            raise RuntimeError("Experimental deterministic HC-head runtime proof failed")
        (OUT/"hc-head-actual-worker-proof.json").write_text(json.dumps(head_markers,indent=2))
'''
source=source[:start]+tests+source[end:]
changes=[
    ('"  DSV4_KP_MM_REGISTER="','"  DSV4_HC_HEAD_DETERMINISTIC=1 DSV4_KP_MM_REGISTER="'),
    ('str(ROOT / "register-a2-hook") + ":"','str(ROOT / "hc-head-deterministic-hook") + ":" + str(ROOT / "register-a2-hook") + ":"'),
    ('sealed_files = [','sealed_files = ["head_determinism_window16.py", "hc-head-deterministic-hook/sitecustomize.py", "hc-head-deterministic-hook/hc_head_deterministic.py", "long_decode_focus16.py", "long_decode16.py", "prefill_warmup.py", '),
]
for old,new in changes:
    if source.count(old)!=1:
        raise RuntimeError("Experimental determinism window derivation mismatch")
    source=source.replace(old,new)
old='        print("CANDIDATE_HEALTH 200", flush=True)'
proof='''
        head_workers=[p for p in psutil.Process(server.pid).children(recursive=True) if p.name().startswith("VLLM::Worker_TP")]
        initial_head_proofs=[json.loads((OUT/("hc-head-deterministic-"+str(p.pid)+".json")).read_text()) for p in head_workers]
        if len(initial_head_proofs)!=4 or any(not x["installed"] or not x["calls"] or x["errors"] or x["calls"]!=x["flag_restored"] for x in initial_head_proofs):
            raise RuntimeError("Experimental deterministic head not active on four workers")
        (OUT/"hc-head-install-proof.json").write_text(json.dumps(initial_head_proofs,indent=2))'''
if source.count(old)!=1:
    raise RuntimeError("Experimental head installation proof derivation mismatch")
source=source.replace(old,old+proof)
generated=ROOT/(args.tag+"-controller.py")
compile(source,str(generated),"exec")
provenance=dict(base_sha256=expected,generated_sha256=hashlib.sha256(source.encode()).hexdigest(),
    arm="J36+EXPERIMENTAL native deterministic HC-head",prefix_cache="off",production_promoted=False,
    numerical_status="Different original-BLAS reduction order; no claim of bitwise equivalence to every old nondeterministic result; not an approved replacement reference")
if args.prepare_only:
    with (ROOT/(args.tag+"-prepare.json")).open("x") as stream:
        json.dump(provenance,stream,indent=2)
    print(json.dumps(provenance))
    raise SystemExit(0)
if not os.environ.get("INVOCATION_ID"):
    raise RuntimeError("Independent systemd restoration invocation required")
with generated.open("x") as stream:
    stream.write(source)
with (ROOT/(args.tag+"-controller-provenance.json")).open("x") as stream:
    json.dump(provenance,stream,indent=2)
ownership=ROOT/(args.tag+"-ownership.json")
state=dict(invocation_id=os.environ["INVOCATION_ID"],stopped_by_this_run=False)
with ownership.open("x") as stream:
    json.dump(state,stream,indent=2)
original=subprocess.run


def owned(command,*a,**kw):
    if isinstance(command,(list,tuple)) and list(command)==["systemctl","--user","stop","dsv4-c2"]:
        state["stopped_by_this_run"]=True
        ownership.write_text(json.dumps(state,indent=2))
    return original(command,*a,**kw)


subprocess.run=owned
sys.argv=[str(generated),args.tag,"--suite","correctness","--prefix-cache","off"]
exec(compile(source,str(generated),"exec"),dict(__file__=str(generated),__name__="__main__"))
