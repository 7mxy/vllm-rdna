"""Bounded original-J36 profiler/census/ledger arm; no numerical-policy change."""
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
    raise RuntimeError("Authoritative model lifecycle changed")
source=base.read_text()
start=source.index('        if options.suite == "prefill":')
end=source.index('        markers = ',start)
source=source[:start]+'''        subprocess.run([VENV,"-B",str(ROOT/"profile_requests16.py"),"http://127.0.0.1:18321",str(OUT/"profile-data")],check=True,timeout=1200)
        workers_profile=[p for p in psutil.Process(server.pid).children(recursive=True) if p.name().startswith("VLLM::Worker_TP")]
        profile_proofs=[dict(pid=p.pid,flags={key:p.environ().get(key,"0") for key in ("DSV4_KP_PROFILE16","DSV4_KP_LEDGER16","DSV4_KP_CENSUS16","DSV4_HC_HEAD_DETERMINISTIC","DSV4_KP_DENSE_2D")}) for p in workers_profile]
        if len(profile_proofs)!=4 or any(x["flags"]["DSV4_HC_HEAD_DETERMINISTIC"]!="0" or x["flags"]["DSV4_KP_DENSE_2D"]!="0" for x in profile_proofs):
            raise RuntimeError("Profiling arm changed numerical/optimisation policy")
        (OUT/"profile-actual-worker-proof.json").write_text(json.dumps(profile_proofs,indent=2))
'''+source[end:]
changes=[
    ('"  DSV4_KP_MM_REGISTER="','"  DSV4_KP_PROFILE16=1 DSV4_KP_LEDGER16=1 DSV4_KP_CENSUS16=1 DSV4_HC_HEAD_DETERMINISTIC=0 DSV4_KP_DENSE_2D=0 DSV4_KP_MM_REGISTER="'),
    ('str(ROOT / "register-a2-hook") + ":"','str(ROOT / "profile-hook") + ":" + str(ROOT) + ":" + str(ROOT / "register-a2-hook") + ":"'),
    ('sealed_files = [','sealed_files = ["profile_ledger_window16.py", "profile_requests16.py", "profile_support16.py", "bounded_profile16.py", "profile-hook/sitecustomize.py", "../kp_profile.py", "long_decode16.py", '),
]
for old,new in changes:
    if source.count(old)!=1:
        raise RuntimeError("Bounded profiling lifecycle derivation mismatch")
    source=source.replace(old,new)
generated=ROOT/(args.tag+"-controller.py")
compile(source,str(generated),"exec")
provenance=dict(base_sha256=expected,generated_sha256=hashlib.sha256(source.encode()).hexdigest(),
    arm="UNCHANGED J36 register-only + bounded diagnostic measurements",prefix_cache="on",performance_claim=False,
    numerical_policy="Original native HC-head BLAS; no deterministic-reference override or dense2D candidate",
    caps=dict(profiled_steps_per_case=8,spans_per_step=1024,replay_groups=128,flush_steps=1,census_captures_per_worker=32,ledger_records_per_worker=160))
if args.prepare_only:
    with (ROOT/(args.tag+"-prepare.json")).open("x") as stream:
        json.dump(provenance,stream,indent=2)
    print(json.dumps(provenance))
    raise SystemExit(0)
if not os.environ.get("INVOCATION_ID"):
    raise RuntimeError("Independent systemd restoration required")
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
sys.argv=[str(generated),args.tag,"--suite","prefill","--prefix-cache","on"]
exec(compile(source,str(generated),"exec"),dict(__file__=str(generated),__name__="__main__"))
