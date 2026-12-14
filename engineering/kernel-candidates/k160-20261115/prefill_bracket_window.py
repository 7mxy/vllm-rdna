"""Matched baseline/candidate prefill bracket using the sealed owned-window lifecycle."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("tag")
parser.add_argument("--arm", choices=("baseline", "candidate"), required=True)
parser.add_argument("--prepare-only", action="store_true")
options = parser.parse_args()
if not re.fullmatch(r"register-a[0-9]+", options.tag):
    raise ValueError("Invalid owned-window tag")
base = ROOT / "model_window.py"
expected = "119fd284619b47b7d5811b8bc18993f95010244842f291aafd9472786348387e"
if hashlib.sha256(base.read_bytes()).hexdigest() != expected:
    raise RuntimeError("Sealed base controller changed")
source = base.read_text()
old = '        print("CANDIDATE_HEALTH 200", flush=True)'
warmup = '\n        subprocess.run([VENV,"-B",str(ROOT/"prefill_warmup.py"),"http://127.0.0.1:18321",str(OUT/"warmup"),TAG],check=True,timeout=300)'
assert source.count(old) == 1
source = source.replace(old, old + warmup)
start = source.index('            subprocess.run([VENV, "-B", str(ROOT / "long_context_gate.py"),')
end = source.index('        markers = ', start)
source = source[:start] + source[end:]
if options.arm == "candidate":
    proof = '''
        workers2d=[p for p in psutil.Process(server.pid).children(recursive=True) if p.name().startswith("VLLM::Worker_TP")]
        proof2d=[json.loads((OUT/("dense-2d-"+str(p.pid)+".json")).read_text()) for p in workers2d]
        if len(proof2d)!=4 or any(x["sha256"]!="0037d6c2c88b8f17ad75de79dcf66c04c8b6d74276f0300d7ba4d6992352a418" or x["mismatches"] for x in proof2d):
            raise RuntimeError("Candidate worker installation proof failed")
        (OUT/"large-row-install-proof.json").write_text(json.dumps(proof2d,indent=2))'''
    source = source.replace('        print("CANDIDATE_HEALTH 200", flush=True)',
                            '        print("CANDIDATE_HEALTH 200", flush=True)' + proof)
    replacements = [
        ('"  DSV4_KP_MM_REGISTER="', '"  DSV4_KP_DENSE_2D=1 DSV4_KP_MM_REGISTER="'),
        ('str(ROOT / "register-a2-hook") + ":"', 'str(ROOT / "dense-2d-hook") + ":" + str(ROOT / "register-a2-hook") + ":"'),
    ]
    for old, new in replacements:
        if source.count(old) != 1:
            raise RuntimeError("Candidate derivation mismatch")
        source = source.replace(old, new)
source = source.replace('sealed_files = [', 'sealed_files = ["prefill_bracket_window.py", "prefill_warmup.py", "dense-2d-hook/sitecustomize.py", "dense-2d-hook/dense_2d_hook.py", "dense-2d-policy.json", "build-dense-2d-a1/kp_dense_2d_a1.so", ')
generated = ROOT / (options.tag + "-controller.py")
compile(source, str(generated), "exec")
provenance = dict(base_sha256=expected, generated_sha256=hashlib.sha256(source.encode()).hexdigest(),
    arm=options.arm, warmup="Same different-content8K, then three synthetics, matched decode, TF85, full prefill in both arms",
    gates="Repeat numerical/performance gates; omit already-qualified native200K/capacity/tools from timing repetition")
if options.prepare_only:
    with (ROOT / (options.tag + "-prepare.json")).open("x") as stream:
        json.dump(provenance, stream, indent=2)
    print(json.dumps(provenance))
    raise SystemExit(0)
with generated.open("x") as stream:
    stream.write(source)
with (ROOT / (options.tag + "-controller-provenance.json")).open("x") as stream:
    json.dump(provenance, stream, indent=2)
ownership = ROOT / (options.tag + "-ownership.json")
state = dict(invocation_id=os.environ.get("INVOCATION_ID"), stopped_by_this_run=False)
if not state["invocation_id"]:
    raise RuntimeError("Independent systemd restoration invocation required")
with ownership.open("x") as stream:
    json.dump(state, stream, indent=2)
original = subprocess.run


def owned(args, *a, **kw):
    if isinstance(args, (list, tuple)) and list(args) == ["systemctl", "--user", "stop", "dsv4-c2"]:
        state["stopped_by_this_run"] = True
        ownership.write_text(json.dumps(state, indent=2))
    return original(args, *a, **kw)


subprocess.run = owned
import sys
sys.argv = [str(generated), options.tag, "--suite", "prefill"]
exec(compile(source, str(generated), "exec"), dict(__file__=str(generated), __name__="__main__"))
