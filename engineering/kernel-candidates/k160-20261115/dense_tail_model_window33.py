"""Full additive-tail candidate qualification, without numerical-policy changes."""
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
changes=[
    ('"  DSV4_KP_MM_REGISTER="','"  DSV4_KP_DENSE_2D=1 DSV4_HC_HEAD_DETERMINISTIC=0 DSV4_KP_POST_CAPTURE_EMPTY_CACHE=0 DSV4_KP_PROFILE16=0 DSV4_KP_LEDGER16=0 DSV4_KP_CENSUS16=0 DSV4_KP_MM_REGISTER="'),
    ('str(ROOT / "register-a2-hook") + ":"','str(ROOT / "dense-2d-tail-hook") + ":" + str(ROOT / "register-a2-hook") + ":"'),
    ('sealed_files = [','sealed_files = ["dense_tail_model_window33.py", "dense-2d-tail-hook/sitecustomize.py", "dense-2d-tail-hook/dense_tail_hook.py", "dense-2d-hook/dense_2d_hook.py", "dense-2d-tail-policy.json", "BUILD-DENSE-TAIL-POLICY-A33.json", "build-dense-2d-a1/kp_dense_2d_a1.so", "prefill_warmup.py", "compare_200k.py", '),
]
for old,new in changes:
    if source.count(old)!=1:
        raise RuntimeError("Tail full-model derivation mismatch")
    source=source.replace(old,new)
old='        print("CANDIDATE_HEALTH 200", flush=True)'
proof='''
        dense_workers=[p for p in psutil.Process(server.pid).children(recursive=True) if p.name().startswith("VLLM::Worker_TP")]
        installed=[json.loads((OUT/("dense-2d-"+str(p.pid)+".json")).read_text()) for p in dense_workers]
        if len(installed)!=4 or any(row["sha256"]!="0037d6c2c88b8f17ad75de79dcf66c04c8b6d74276f0300d7ba4d6992352a418" or row["policy_sha256"]!="3fdf7cc14415bd6b7c95b620f82d0142c010782e756730118603e128c24f5ba6" or row["mismatches"] for row in installed):
            raise RuntimeError("Additive tail policy not installed on four workers")
        (OUT/"dense-tail-install-proof.json").write_text(json.dumps(installed,indent=2))
        subprocess.run([VENV,"-B",str(ROOT/"prefill_warmup.py"),"http://127.0.0.1:18321",str(OUT/"warmup"),TAG],check=True,timeout=300)
        warm_proof=[json.loads((OUT/("dense-2d-"+str(p.pid)+".json")).read_text()) for p in dense_workers]
        if any(row["mismatches"] or not any(key.startswith("126x") and count for key,count in row["counts"].items()) for row in warm_proof):
            raise RuntimeError("No live126-row coverage after warmup; refusing uninformative long run")
        (OUT/"dense-tail-warm-coverage.json").write_text(json.dumps(warm_proof,indent=2))'''
if source.count(old)!=1:
    raise RuntimeError("Warm/install proof mismatch")
source=source.replace(old,old+proof)
position=source.index('            subprocess.run([VENV, "-B", str(ROOT / "capacity_gate.py"),')
source=source[:position]+'''            subprocess.run([VENV,"-B",str(ROOT/"compare_200k.py"),TAG+"-native-200k"],check=True,timeout=60)
            check200k=json.loads((ROOT/(TAG+"-native-200k-vs-200k-reference.json")).read_text())
            if not all(check200k[key] for key in ("identical_input_and_sampling","both_strict_exact","token_ids_equal","generated_token_logprob_fp32_bits_equal","ordered_top5_fp32_bits_equal")):
                raise RuntimeError("Additive tail near200K exactness failed")
'''+source[position:]
old='        print("CANDIDATE_TESTS_COMPLETED", flush=True)'
final='''        stats=[json.loads(path.read_text()) for path in OUT.glob("dense-2d-*.json")]
        active=[row for row in stats if row["selected"] and row["checked"]]
        if len(active)!=4 or any(row["mismatches"] or row["policy_sha256"]!="3fdf7cc14415bd6b7c95b620f82d0142c010782e756730118603e128c24f5ba6" for row in active):
            raise RuntimeError("Additive tail actual-input checks failed")
        (OUT/"dense-tail-actual-worker-proof.json").write_text(json.dumps(active,indent=2))
        print("CANDIDATE_TESTS_COMPLETED", flush=True)'''
if source.count(old)!=1:
    raise RuntimeError("Final tail worker proof mismatch")
source=source.replace(old,final)
generated=ROOT/(args.tag+"-controller.py")
compile(source,str(generated),"exec")
provenance=dict(base_sha256=expected,generated_sha256=hashlib.sha256(source.encode()).hexdigest(),
    policy_sha256="3fdf7cc14415bd6b7c95b620f82d0142c010782e756730118603e128c24f5ba6",prefix_cache="on",
    arm="Existing18dense2D keys plus six measured126-row tails; same0037library",production_promoted=False,
    numerical_policy="Original native HC-head, unchanged accumulation/quantization; no deterministic-reference override or allocator-policy change",
    performance_requirement="Kernel timings do not establish incremental full-model gain; retain matched old-policy controls and require repeatable comparisons")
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
