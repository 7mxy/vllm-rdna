"""CPU-only: clone immutable numerical runtime and prepare, never execute, a launcher."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KP = ROOT.parent
SOURCE = Path("/opt/deepseek-v41/model-storage/dsv4-j35-runtime/vllm")
DEST = HERE / "runtime/vllm"
sys.path.insert(0, str(KP / "release"))
sys.path.insert(0, str(KP))
import deploy_k160 as d
from launcher_environment17 import environment_command


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    d.run(["sha256sum", "-c", str(KP / "release/MANIFEST.sha256")])
    d.run(["sha256sum", "-c", "/opt/deepseek-v41/kernels/prod-j36-register/MANIFEST.sha256"])
    current = d.verify_deployment()
    assert not d.foreign_gpu_processes()
    files = [p for p in SOURCE.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    size = sum(p.stat().st_size for p in files)
    assert size <= 8*1024**3, "Runtime copy exceeds explicit8GiB CPU/disk budget"
    copied = []
    for source in files:
        dest = DEST / source.relative_to(SOURCE)
        digest = sha(source)
        if dest.exists():
            assert sha(dest) == digest, "Existing experimental runtime differs"
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
        assert sha(dest) == digest
        dest.chmod(0o444)
        copied.append(dict(source=str(source), copy=str(dest), sha256=digest))
    (HERE / "runtime-source-manifest.json").write_text(json.dumps(copied, indent=2))
    preservation = dict(service=d.service_state(), verification=current,
        runtime_files=len(copied), runtime_bytes=size,
        source_j40_manifest_sha256=sha(KP / "release/MANIFEST.sha256"),
        sealed_j36_manifest_sha256=sha("/opt/deepseek-v41/kernels/prod-j36-register/MANIFEST.sha256"),
        source_dropins={str(p):sha(p) for p in d.DROPIN_LIVE.parent.glob("*.conf")},
        j40_launcher_sha256=sha(KP / "release/serve_c2_k160_dense2d.sh"),
        maintenance_authorised=False)
    (HERE / "preservation.json").write_text(json.dumps(preservation, indent=2))
    # Extract only env-i and argv. NEVER execute the production boot preamble:
    # it clears live proof directories and mutates production output/cache paths.
    assignments, argv = environment_command((KP / "release/serve_c2_k160_dense2d.sh").read_text())
    assert argv[-2:] == [">>$LOG", "2>&1"]
    argv = argv[:-2]
    expansions = {"$P":str(HERE / "runtime-state"), "$BOOT":str(HERE / "attempt/evidence"),
                  "$PORT":"18321"}
    def expand(value):
        for token, target in sorted(expansions.items(), key=lambda item:-len(item[0])):
            value = value.replace(token, target)
        assert "$" not in value, "Unknown shell expansion; refusing to guess"
        return value
    env = {key:expand(value) for key,value in (item.split("=",1) for item in assignments)}
    argv = [expand(token) for token in argv]
    rest = [p for p in env["PYTHONPATH"].split(":") if p != "/opt/deepseek-v41/model-storage/dsv4-j35-runtime"]
    env["PYTHONPATH"] = ":".join([str(HERE / "runtime-site"), str(HERE / "runtime"), *rest])
    env.update(J46_DIAGNOSTICS="1", J46_EVIDENCE_DIR=str(HERE / "attempt/evidence"),
               J46_CONTROL=str(HERE / "attempt/control.json"),
               DSV4_K160_PROOF_DIR=str(HERE / "attempt/evidence/k160-proofs"),
               KP_A2A_KEY="j46-diagnostic-single-attempt")
    assert argv[argv.index("--port")+1] == "18321" and argv[argv.index("--host")+1] == "127.0.0.1"
    for key in ("ARM_OUT", "DSV4_K160_PROOF_DIR", "DSV4_CORRECTNESS_PROOF_DIR", "TRITON_CACHE_DIR", "VLLM_CACHE_ROOT", "TMPDIR"):
        assert str(HERE) in env[key], "Non-isolated mutable path: " + key
    (HERE / "runtime-command.json").write_text(json.dumps(dict(env=env, argv=argv), indent=2))
    seed = Path("/opt/deepseek-v41/build-history/rocm10/phase-c2/j16-prod/cache/triton")
    seed_files = [p for p in seed.rglob("*") if p.is_file() and not p.name.endswith(".lock")]
    seed_bytes = sum(p.stat().st_size for p in seed_files)
    assert seed_bytes <= 4*1024**3, "CPU cache seed exceeds4GiB budget"
    for path in seed_files:
        dest = Path(env["TRITON_CACHE_DIR"]) / path.relative_to(seed)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
    (HERE / "cache-seed.json").write_text(json.dumps(dict(source=str(seed), files=len(seed_files), bytes=seed_bytes)))
    print(json.dumps(dict(runtime_files=len(copied), runtime_bytes=size, production_health=200,
                         status="CPU_PREPARED_NOT_LAUNCHED")))


if __name__ == "__main__":
    main()
