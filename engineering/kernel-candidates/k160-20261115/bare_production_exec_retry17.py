"""A36 retry2 from the validated retry controller, repairing env-i propagation.

Benchmark commands and original guard remain unchanged. Only observation flags
and explicit disabled experimental defaults enter the real launcher whitelist.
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
    raise ValueError("Invalid owned attempt tag")
base=ROOT/"A36-RETRY-CPU-RENDER-20261117.py"
expected="5f40fbf138c3171cc717262079f62f39fa30c562e33ad5af7926f5cde8484c61"
if hashlib.sha256(base.read_bytes()).hexdigest()!=expected:
    raise RuntimeError("CPU-validated retry controller changed")
source=base.read_text()
old='(OUT / "candidate-launcher.sh").write_text(source)'
new='''from launcher_environment17 import prepare_launcher_environment
source,visibility_exec_proof=prepare_launcher_environment(source)
(OUT/"launcher-environment-proof.json").write_text(json.dumps(visibility_exec_proof,indent=2))
(OUT / "candidate-launcher.sh").write_text(source)'''
if source.count(old)!=1:
    raise RuntimeError("Actual launcher environment injection point missing")
source=source.replace(old,new)
old='sealed_files = ['
if source.count(old)!=1:
    raise RuntimeError("Retry source seal insertion missing")
source=source.replace(old,'sealed_files = ["bare_production_exec_retry17.py", "launcher_environment17.py", "test_launcher_environment17.py", "A36-RETRY-CPU-RENDER-20261117.py", ')
generated=ROOT/(args.tag+"-controller.py")
compile(source,str(generated),"exec")
provenance=dict(campaign_stage="A36 direct production baseline",attempt_tag=args.tag,attempt=2,
    validated_parent_sha256=expected,generated_sha256=hashlib.sha256(source.encode()).hexdigest(),
    benchmark="Identical original subprocess commands and original assertion; launcher model args unchanged",
    correction="SPT_NOENV1 and explicit experimental0 flags inside env-i whitelist, not only systemd parent",
    production_changed=False,numerical_policy_changed=False)
if args.prepare_only:
    with (ROOT/(args.tag+"-prepare.json")).open("x") as stream:
        json.dump(provenance,stream,indent=2)
    with (ROOT/"A36-RETRY2-CPU-RENDER-20261117.py").open("x") as stream:
        stream.write(source)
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
original_run=subprocess.run


def owned(command,*a,**kw):
    if isinstance(command,(list,tuple)) and list(command)==["systemctl","--user","stop","dsv4-c2"]:
        state["stopped_by_this_run"]=True
        ownership.write_text(json.dumps(state,indent=2))
    return original_run(command,*a,**kw)


subprocess.run=owned
sys.argv=[str(generated),args.tag,"--suite","prefill","--prefix-cache","on","--register","on"]
exec(compile(source,str(generated),"exec"),dict(__file__=str(generated),__name__="__main__"))
