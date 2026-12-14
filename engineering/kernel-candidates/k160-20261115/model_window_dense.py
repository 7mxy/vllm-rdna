"""Derive a frozen dense-candidate controller without editing the validated A5 controller."""
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
prepare_only = sys.argv[-1:] == ["--prepare-only"]
if prepare_only:
    sys.argv.pop()
tag = sys.argv[1]
if not re.fullmatch(r"register-a[0-9]+",tag):
    raise ValueError("Invalid dense experimental tag")
base = ROOT / "model_window.py"
source = base.read_text()
expected = "119fd284619b47b7d5811b8bc18993f95010244842f291aafd9472786348387e"
if hashlib.sha256(base.read_bytes()).hexdigest() != expected:
    raise RuntimeError("A5 controller changed; review before deriving a new experiment")
changes = [
    ('        print("CANDIDATE_HEALTH 200", flush=True)',
     '        print("CANDIDATE_HEALTH 200", flush=True)\n'
     '        proof_workers = [process for process in psutil.Process(server.pid).children(recursive=True) if process.name().startswith("VLLM::Worker_TP")]\n'
     '        if len(proof_workers) != 4:\n'
     '            raise RuntimeError("Four candidate workers missing before benchmarking")\n'
     '        install_proofs = [json.loads((OUT / ("dense-lds-"+str(process.pid)+".json")).read_text()) for process in proof_workers]\n'
     '        if any(item["sha256"] != "f60d4f0a55a0ba6ef8898c2a8992652adb2bcd3274f1d84836b03cc13a8e7a1f" for item in install_proofs):\n'
     '            raise RuntimeError("Dense flag-on installation proof failed before benchmarking")\n'
     '        (OUT / "dense-install-proof.json").write_text(json.dumps(install_proofs,indent=2))'),
    ('"  DSV4_KP_MM_REGISTER="', '"  DSV4_KP_DENSE_LDS=1 DSV4_KP_DENSE_LDS_SELFCHECK=3 DSV4_KP_MM_REGISTER="'),
    ('str(ROOT / "register-a2-hook") + ":"',
     'str(ROOT / "dense-lds-hook") + ":" + str(ROOT / "register-a2-hook") + ":"'),
    ('sealed_files = [',
     'sealed_files = ["dense-lds-hook/sitecustomize.py", "dense-lds-hook/dense_lds_hook.py", '
     '"dense-pair-policy.json", "build-dense-pair-a1/kp_dense_pair_a1.so", "kp_dense_pair.cu", "model_window_dense.py", '),
    ('        if options.suite == "prefill":\n            for repeat in range(3):',
     '        if True:  # Identical synthetic-first warmup order for the fresh control.\n            for repeat in range(3):'),
    ('        print("CANDIDATE_TESTS_COMPLETED", flush=True)',
     '        dense_markers = [json.loads(path.read_text()) for path in OUT.glob("dense-lds-*.json")]\n'
     '        dense_active = [value for value in dense_markers if value["selected"]]\n'
     '        if len(dense_active) != 4 or any(value["mismatches"] or not value["checked"] for value in dense_active):\n'
     '            raise RuntimeError("Dense integration missing or actual-input checks failed")\n'
     '        print("CANDIDATE_TESTS_COMPLETED", flush=True)'),
    ('        if options.suite == "correctness":\n',
     '        pre_tf_dense = [json.loads(path.read_text()) for path in OUT.glob("dense-lds-*.json")]\n'
     '        if len([item for item in pre_tf_dense if item["selected"] and item["checked"] and not item["mismatches"]]) != 4:\n'
     '            raise RuntimeError("Dense dispatch not active on all workers; refuse expensive qualification")\n'
     '        if options.suite == "correctness":\n'),
]
for old,new in changes:
    if source.count(old) != 1:
        raise RuntimeError("Controller derivation mismatch: "+old)
    source = source.replace(old,new)
generated = ROOT / (tag+"-controller.py")
compile(source,str(generated),"exec")
if prepare_only:
    with (ROOT/("DENSE-CONTROLLER-PREPARE-"+tag+".json")).open("x") as stream:
        json.dump(dict(passed=True,base_sha256=expected,
            generated_sha256=hashlib.sha256(source.encode()).hexdigest(),
            model_or_gpu_operations=False),stream,indent=2)
    print("DENSE_CONTROLLER_PREPARE passed",flush=True)
    raise SystemExit(0)
with generated.open("x") as stream:
    stream.write(source)
with (ROOT/(tag+"-controller-provenance.json")).open("x") as stream:
    json.dump(dict(base=str(base),base_sha256=expected,generated=str(generated),
        generated_sha256=hashlib.sha256(source.encode()).hexdigest(),
        changes=[old for old,new in changes],
        production_baseline="J36 register-only; candidate adds default-off measured dense-LDS dispatch only"),stream,indent=2)
exec(compile(source,str(generated),"exec"),dict(__file__=str(generated),__name__="__main__"))
