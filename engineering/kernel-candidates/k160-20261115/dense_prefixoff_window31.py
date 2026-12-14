"""Complete existing sealed dense2D candidate gates with prefix caching off.

No allocator-policy change, deterministic HC-head override, new arithmetic or
production promotion. Preserve all old-reference gates and failure evidence.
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
    raise RuntimeError("Authoritative lifecycle changed")
source=base.read_text()
start=source.index('        if options.suite == "prefill":')
end=source.index('        markers = ',start)
source=source[:start]+'''        subprocess.run([VENV,"-B",str(ROOT/"teacher_gate.py"),"http://127.0.0.1:18321",TAG+"-teacher59k"],check=True,timeout=1700)
        subprocess.run([VENV,"-B",str(ROOT/"long_context_gate.py"),"http://127.0.0.1:18321",TAG+"-native-200k"],check=True,timeout=1300)
        subprocess.run([VENV,"-B",str(ROOT/"compare_200k.py"),TAG+"-native-200k"],check=True,timeout=60)
        comparison=json.loads((ROOT/(TAG+"-native-200k-vs-200k-reference.json")).read_text())
        if not all(comparison[key] for key in ("identical_input_and_sampling","both_strict_exact","token_ids_equal","generated_token_logprob_fp32_bits_equal","ordered_top5_fp32_bits_equal")):
            raise RuntimeError("Near200K original-reference exactness failed")
        subprocess.run([VENV,"-B",str(ROOT/"capacity_gate.py"),"http://127.0.0.1:18321",TAG+"-capacity"],check=True,timeout=1100)
        subprocess.run([VENV,"-B",str(KP/"tools/tool_call_gate.py"),"http://127.0.0.1:18321",str(OUT/"tools.json")],check=True,timeout=300)
        actual=[json.loads(path.read_text()) for path in OUT.glob("dense-2d-*.json")]
        active=[row for row in actual if row["selected"] and row["checked"]]
        if len(active)!=4 or any(row["mismatches"] for row in active):
            raise RuntimeError("Four-worker actual-input dense2D proof failed")
        (OUT/"dense2d-actual-worker-proof.json").write_text(json.dumps(active,indent=2))
'''+source[end:]
old='if options.suite == "prefill":'
if source.count(old)!=1:
    raise RuntimeError("Compiled-code cache seed mismatch")
source=source.replace(old,'if True:  # Compiled code only; KV/prefix cache remains off')
changes=[
    ('"  DSV4_KP_MM_REGISTER="','"  DSV4_KP_DENSE_2D=1 DSV4_HC_HEAD_DETERMINISTIC=0 DSV4_KP_POST_CAPTURE_EMPTY_CACHE=0 DSV4_KP_PROFILE16=0 DSV4_KP_LEDGER16=0 DSV4_KP_CENSUS16=0 DSV4_KP_MM_REGISTER="'),
    ('str(ROOT / "register-a2-hook") + ":"','str(ROOT / "dense-2d-hook") + ":" + str(ROOT / "register-a2-hook") + ":"'),
    ('sealed_files = [','sealed_files = ["dense_prefixoff_window31.py", "dense-2d-hook/sitecustomize.py", "dense-2d-hook/dense_2d_hook.py", "dense-2d-policy.json", "build-dense-2d-a1/kp_dense_2d_a1.so", "teacher_gate.py", "long_context_gate.py", "capacity_gate.py", "compare_200k.py", '),
]
for old,new in changes:
    if source.count(old)!=1:
        raise RuntimeError("Prefix-off candidate derivation mismatch")
    source=source.replace(old,new)
old='        print("CANDIDATE_HEALTH 200", flush=True)'
proof='''
        dense_workers=[p for p in psutil.Process(server.pid).children(recursive=True) if p.name().startswith("VLLM::Worker_TP")]
        installs=[json.loads((OUT/("dense-2d-"+str(p.pid)+".json")).read_text()) for p in dense_workers]
        if len(installs)!=4 or any(row["sha256"]!="0037d6c2c88b8f17ad75de79dcf66c04c8b6d74276f0300d7ba4d6992352a418" or row["mismatches"] for row in installs):
            raise RuntimeError("Four-worker dense2D sealed installation failed")
        (OUT/"dense2d-install-proof.json").write_text(json.dumps(installs,indent=2))'''
if source.count(old)!=1:
    raise RuntimeError("Installation proof derivation mismatch")
source=source.replace(old,old+proof)
generated=ROOT/(args.tag+"-controller.py")
compile(source,str(generated),"exec")
provenance=dict(base_sha256=expected,generated_sha256=hashlib.sha256(source.encode()).hexdigest(),
    arm="Existing sealed dense2D0037 candidate; prefix-cache-off qualification",prefix_cache="off",code_cache_seeded=True,
    numerical_policy="Original native HC-head BLAS, unchanged quantization/accumulation, no reference override",
    allocator_release=False,production_promoted=False)
if args.prepare_only:
    with (ROOT/(args.tag+"-prepare.json")).open("x") as stream:
        json.dump(provenance,stream,indent=2)
    print(json.dumps(provenance))
    raise SystemExit(0)
if not os.environ.get("INVOCATION_ID"):
    raise RuntimeError("Independent restoration invocation required")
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
