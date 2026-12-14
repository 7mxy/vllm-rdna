"""Derive a short-probe-first2D arm while preserving the validated base controller."""
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parent
prepare_only=sys.argv[-1:]==["--prepare-only"]
if prepare_only: sys.argv.pop()
tag=sys.argv[1]
if not re.fullmatch(r"register-a[0-9]+",tag): raise ValueError("Invalid2D arm")
base=ROOT/"model_window.py"
source=base.read_text()
expected="119fd284619b47b7d5811b8bc18993f95010244842f291aafd9472786348387e"
if hashlib.sha256(base.read_bytes()).hexdigest()!=expected: raise RuntimeError("Base controller changed")
changes=[
 ('"  DSV4_KP_MM_REGISTER="','"  DSV4_KP_DENSE_2D=1 DSV4_KP_MM_REGISTER="'),
 ('str(ROOT / "register-a2-hook") + ":"','str(ROOT / "dense-2d-hook") + ":" + str(ROOT / "register-a2-hook") + ":"'),
 ('sealed_files = [','sealed_files = ["dense-2d-hook/sitecustomize.py", "dense-2d-hook/dense_2d_hook.py", "dense-2d-policy.json", "build-dense-2d-a1/kp_dense_2d_a1.so", "kp_dense_2d.cu", "model_window_prefill2d.py", "prefill_subset.py", "judge_prefill_probe.py", '),
 ('if options.suite == "prefill":\n    cache_source', 'if True:  # Fair warm code cache for the short probe.\n    cache_source'),
 ('        if options.suite == "prefill":\n            for repeat in range(3):','        if True:\n            for repeat in range(3):'),
 ('        print("CANDIDATE_HEALTH 200", flush=True)',
  '        print("CANDIDATE_HEALTH 200", flush=True)\n'
  '        workers2d=[p for p in psutil.Process(server.pid).children(recursive=True) if p.name().startswith("VLLM::Worker_TP")]\n'
  '        installed2d=[json.loads((OUT/("dense-2d-"+str(p.pid)+".json")).read_text()) for p in workers2d]\n'
  '        if len(installed2d)!=4 or any(x["sha256"]!="0037d6c2c88b8f17ad75de79dcf66c04c8b6d74276f0300d7ba4d6992352a418" for x in installed2d):\n'
  '            raise RuntimeError("Large-row flag-on proof missing")\n'
  '        (OUT/"large-row-install-proof.json").write_text(json.dumps(installed2d,indent=2))\n'
  '        subprocess.run([VENV,"-B",str(ROOT/"prefill_subset.py"),"http://127.0.0.1:18321",str(OUT/"probe"),TAG],check=True,timeout=700)\n'
  '        subprocess.run([VENV,"-B",str(ROOT/"judge_prefill_probe.py"),TAG],check=True,timeout=30)'),
 ('        print("CANDIDATE_TESTS_COMPLETED", flush=True)',
  '        stats2d=[json.loads(p.read_text()) for p in OUT.glob("dense-2d-*.json")]\n'
  '        if len([x for x in stats2d if x["selected"] and x["checked"] and not x["mismatches"]])!=4:\n'
  '            raise RuntimeError("Large-row actual-input proof missing")\n'
  '        print("CANDIDATE_TESTS_COMPLETED", flush=True)')]
for old,new in changes:
    if source.count(old)!=1: raise RuntimeError("2D derivation mismatch: "+old)
    source=source.replace(old,new)
generated=ROOT/(tag+"-controller.py")
compile(source,str(generated),"exec")
if prepare_only:
    with (ROOT/(tag+"-prepare.json")).open("x") as stream:
        json.dump(dict(passed=True,base_sha256=expected,generated_sha256=hashlib.sha256(source.encode()).hexdigest(),gpu_operations=False),stream,indent=2)
    raise SystemExit(0)
with generated.open("x") as stream: stream.write(source)
with (ROOT/(tag+"-controller-provenance.json")).open("x") as stream:
    json.dump(dict(base_sha256=expected,generated_sha256=hashlib.sha256(source.encode()).hexdigest(),
        feature="2D large-row only; decoder remains currentJ36"),stream,indent=2)
exec(compile(source,str(generated),"exec"),dict(__file__=str(generated),__name__="__main__"))
