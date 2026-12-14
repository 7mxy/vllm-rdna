"""Baseline-only diagnostic: no replacement arithmetic and no throughput claims."""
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
    raise RuntimeError("Sealed base changed")
source=base.read_text()
start=source.index('        if options.suite == "prefill":')
end=source.index('        markers = ',start)
tests='''        subprocess.run([VENV,"-B",str(ROOT/"prefill_warmup.py"),"http://127.0.0.1:18321",str(OUT/"warmup"),TAG],check=True,timeout=300)
        for repeat in range(2):
            subprocess.run([VENV,"-B",str(ROOT/"observed_focus_request16.py"),"http://127.0.0.1:18321",str(OUT/("focus-r"+str(repeat)))],check=True,timeout=1200)
'''
source=source[:start]+tests+source[end:]
changes=[
    ('"  DSV4_KP_MM_REGISTER="','"  DSV4_LP_OBSERVER=1 DSV4_KP_MM_REGISTER="'),
    ('str(ROOT / "register-a2-hook") + ":"','str(ROOT / "lp-observer-hook") + ":" + str(ROOT / "register-a2-hook") + ":"'),
    ('sealed_files = [','sealed_files = ["lp_observer_window16.py", "observed_focus_request16.py", "lp-observer-hook/sitecustomize.py", "lp-observer-hook/lp_observer.py", "long_decode16.py", '),
]
for old,new in changes:
    if source.count(old)!=1:
        raise RuntimeError("Observer derivation mismatch")
    source=source.replace(old,new)
generated=ROOT/(args.tag+"-controller.py")
compile(source,str(generated),"exec")
provenance=dict(base_sha256=expected,generated_sha256=hashlib.sha256(source.encode()).hexdigest(),
    arm="J36baseline+diagnosticobserver",prefix_cache="off",returns_original_logprobs=True,
    purpose="Hash full raw logits and logprobs; repeat same log-softmax input without changing consumed result; not performance evidence")
if args.prepare_only:
    with (ROOT/(args.tag+"-prepare.json")).open("x") as stream:
        json.dump(provenance,stream,indent=2)
    print(json.dumps(provenance))
    raise SystemExit(0)
if not os.environ.get("INVOCATION_ID"):
    raise RuntimeError("Independent systemd invocation required")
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
