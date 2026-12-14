"""Default-off post-capture cache-release study with unchanged numerical policy."""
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
tests='''        subprocess.run([VENV,"-B",str(ROOT/"cache_release_smoke30.py"),"http://127.0.0.1:18321",str(OUT)],check=True,timeout=200)
        subprocess.run([VENV,"-B",str(ROOT/"teacher_gate.py"),"http://127.0.0.1:18321",TAG+"-teacher59k"],check=True,timeout=1700)
        subprocess.run([VENV,"-B",str(ROOT/"cache_release_gate30.py"),"native-200k","http://127.0.0.1:18321",TAG],check=True,timeout=1350)
        subprocess.run([VENV,"-B",str(ROOT/"compare_200k.py"),TAG+"-native-200k"],check=True,timeout=60)
        comparison=json.loads((ROOT/(TAG+"-native-200k-vs-200k-reference.json")).read_text())
        if not all(comparison[key] for key in ("identical_input_and_sampling","both_strict_exact","token_ids_equal","generated_token_logprob_fp32_bits_equal","ordered_top5_fp32_bits_equal")):
            raise RuntimeError("Near200K original-reference exactness failed")
        subprocess.run([VENV,"-B",str(ROOT/"cache_release_gate30.py"),"capacity","http://127.0.0.1:18321",TAG],check=True,timeout=1150)
        subprocess.run([VENV,"-B",str(KP/"tools/tool_call_gate.py"),"http://127.0.0.1:18321",str(OUT/"tools.json")],check=True,timeout=300)
'''
source=source[:start]+tests+source[end:]
# Compiled-code seeding does not copy KV state and is independent of prefix caching.
old='if options.suite == "prefill":'
if source.count(old)!=1:
    raise RuntimeError("Compiled-cache seed derivation mismatch")
source=source.replace(old,'if True:  # Isolated compiled-code snapshot; prefix cache remains off')
changes=[
    ('"  DSV4_KP_MM_REGISTER="','"  DSV4_KP_POST_CAPTURE_EMPTY_CACHE=1 DSV4_HC_HEAD_DETERMINISTIC=0 DSV4_KP_DENSE_2D=0 DSV4_KP_PROFILE16=0 DSV4_KP_LEDGER16=0 DSV4_KP_CENSUS16=0 DSV4_KP_MM_REGISTER="'),
    ('str(ROOT / "register-a2-hook") + ":"','str(ROOT / "cache-release-hook") + ":" + str(ROOT) + ":" + str(ROOT / "register-a2-hook") + ":"'),
    ('sealed_files = [','sealed_files = ["cache_release_window30.py", "cache-release-hook/sitecustomize.py", "cache-release-hook/cache_release.py", "cache_release_gate30.py", "cache_release_smoke30.py", "profile_support16.py", "teacher_gate.py", "long_context_gate.py", "capacity_gate.py", "compare_200k.py", '),
]
for old,new in changes:
    if source.count(old)!=1:
        raise RuntimeError("Cache-release model derivation mismatch")
    source=source.replace(old,new)
old='        print("CANDIDATE_HEALTH 200", flush=True)'
proof='''
        release_workers=[p for p in psutil.Process(server.pid).children(recursive=True) if p.name().startswith("VLLM::Worker_TP")]
        release_proofs=[json.loads((OUT/("cache-release-"+str(p.pid)+".json")).read_text()) for p in release_workers]
        (OUT/"cache-release-four-worker-proof.json").write_text(json.dumps(release_proofs,indent=2))
        if len(release_proofs)!=4 or any(not x["passed"] for x in release_proofs):
            raise RuntimeError("Cache-release live-state preservation proof failed")
        if any(x["driver_free_gain_bytes"]<32*1024*1024 for x in release_proofs):
            raise RuntimeError("Cache-release resource triage: less than32MiB reported driver-free gain; preserve result and restore rather than run long gates")'''
if source.count(old)!=1:
    raise RuntimeError("Cache-release startup proof derivation mismatch")
source=source.replace(old,old+proof)
generated=ROOT/(args.tag+"-controller.py")
compile(source,str(generated),"exec")
provenance=dict(base_sha256=expected,generated_sha256=hashlib.sha256(source.encode()).hexdigest(),
    arm="J36 register-only + one default-off post-capture allocator-cache release",prefix_cache="off",
    numerical_policy="Original HC-head/native BLAS and original quantization/accumulation; no dense2D or deterministic-reference override",
    continuation_gate="All four GPUs preserve allocated/private-pool bytes and parameter/KV pointers; gain at least32MiB reported driver-free before long qualification",
    code_cache_seeded=True,production_promoted=False)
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
