"""Sealed owned private long-decode window with independent systemd restoration."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("tag")
parser.add_argument("--arm", choices=("baseline", "candidate"), required=True)
parser.add_argument("--prefix-cache", choices=("on", "off"), default="on")
parser.add_argument("--prepare-only", action="store_true")
args = parser.parse_args()
if not re.fullmatch(r"register-a[0-9]+", args.tag):
    raise ValueError("Invalid owned tag")
base = ROOT/"model_window.py"
base_sha = "119fd284619b47b7d5811b8bc18993f95010244842f291aafd9472786348387e"
if hashlib.sha256(base.read_bytes()).hexdigest() != base_sha:
    raise RuntimeError("Authoritative base controller changed")
source = base.read_text()
start = source.index('        if options.suite == "prefill":')
end = source.index('        markers = ', start)
tests = '''        subprocess.run([VENV,"-B",str(ROOT/"prefill_warmup.py"),"http://127.0.0.1:18321",str(OUT/"warmup"),TAG],check=True,timeout=300)
        for repeat in range(3):
            subprocess.run([VENV,"-B",str(ROOT/"matched_decode.py"),"http://127.0.0.1:18321",str(OUT/("matched-r"+str(repeat)+".json"))],check=True,timeout=300)
        subprocess.run([VENV,"-B",str(ROOT/"long_decode16.py"),"http://127.0.0.1:18321",str(OUT/"long-decode")],check=True,timeout=2400)
'''
source = source[:start] + tests + source[end:]
if args.arm == "candidate":
    replacements = [
        ('"  DSV4_KP_MM_REGISTER="', '"  DSV4_KP_DENSE_2D=1 DSV4_KP_MM_REGISTER="'),
        ('str(ROOT / "register-a2-hook") + ":"', 'str(ROOT / "dense-2d-hook") + ":" + str(ROOT / "register-a2-hook") + ":"'),
    ]
    for old, new in replacements:
        if source.count(old) != 1:
            raise RuntimeError("Candidate derivation mismatch")
        source = source.replace(old, new)
    proof = '''
        workers2d=[p for p in psutil.Process(server.pid).children(recursive=True) if p.name().startswith("VLLM::Worker_TP")]
        proof2d=[json.loads((OUT/("dense-2d-"+str(p.pid)+".json")).read_text()) for p in workers2d]
        if len(proof2d)!=4 or any(x["sha256"]!="0037d6c2c88b8f17ad75de79dcf66c04c8b6d74276f0300d7ba4d6992352a418" or x["mismatches"] for x in proof2d):
            raise RuntimeError("Candidate worker installation proof failed")
        (OUT/"large-row-install-proof.json").write_text(json.dumps(proof2d,indent=2))'''
    old = '        print("CANDIDATE_HEALTH 200", flush=True)'
    assert source.count(old) == 1
    source = source.replace(old, old+proof)
source = source.replace('sealed_files = [', 'sealed_files = ["long_decode_window.py", "long_decode16.py", "prefill_warmup.py", "dense-2d-hook/sitecustomize.py", "dense-2d-hook/dense_2d_hook.py", "dense-2d-policy.json", "build-dense-2d-a1/kp_dense_2d_a1.so", ')
generated = ROOT/(args.tag+"-controller.py")
compile(source, str(generated), "exec")
provenance = dict(base_sha256=base_sha, generated_sha256=hashlib.sha256(source.encode()).hexdigest(),
    arm=args.arm, prefix_cache=args.prefix_cache, phase_order="Different8Kwarmup; three matched-decode repetitions; controlled59K/131K/200K native-chat512maxoutput",
    no_eos_override=True, context_cap_unchanged=True)
if args.prepare_only:
    with (ROOT/(args.tag+"-prepare.json")).open("x") as stream:
        json.dump(provenance, stream, indent=2)
    print(json.dumps(provenance))
    raise SystemExit(0)
if not os.environ.get("INVOCATION_ID"):
    raise RuntimeError("Systemd invocation-owned restoration required")
with generated.open("x") as stream:
    stream.write(source)
with (ROOT/(args.tag+"-controller-provenance.json")).open("x") as stream:
    json.dump(provenance, stream, indent=2)
ownership = ROOT/(args.tag+"-ownership.json")
state = dict(invocation_id=os.environ["INVOCATION_ID"], stopped_by_this_run=False)
with ownership.open("x") as stream:
    json.dump(state, stream, indent=2)
original = subprocess.run


def owned(command, *a, **kw):
    if isinstance(command, (list, tuple)) and list(command) == ["systemctl", "--user", "stop", "dsv4-c2"]:
        state["stopped_by_this_run"] = True
        ownership.write_text(json.dumps(state, indent=2))
    return original(command, *a, **kw)


subprocess.run = owned
# Cache-on performance arms get the same independent compiled-Triton snapshot
# as the prefill brackets; cache-off is a separately labelled correctness arm.
suite = "prefill" if args.prefix_cache == "on" else "correctness"
sys.argv = [str(generated), args.tag, "--suite", suite, "--prefix-cache", args.prefix_cache]
exec(compile(source, str(generated), "exec"), dict(__file__=str(generated), __name__="__main__"))
