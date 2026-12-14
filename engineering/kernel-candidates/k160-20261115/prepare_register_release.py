"""Stage immutable qualified addon and rollback assets. Does not change the live service."""
import datetime
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
KP = ROOT.parent
PACKAGE = KP / "prod-j36-register"
BASE = Path("/opt/deepseek-v41/build-history/rocm10/phase-c2")
OLD = BASE / "serve_c2_j35.sh"
NEW = BASE / "serve_c2_j36_register.sh"
DROPIN = Path("/opt/deepseek-v41/host/.config/systemd/user/dsv4-c2.service.d/j16.conf")
OVERLAY = DROPIN.parent / "j36-register.conf"
qualification = json.loads((ROOT / "REGISTER-RELEASE-QUALIFICATION.json").read_text())
if not qualification["passed"]:
    raise RuntimeError("Release qualification not passed")
if hashlib.sha256(OLD.read_bytes()).hexdigest() != "1950389eeacc91019526c0e7e3d884667efce4789f3946401105192f042a517a":
    raise RuntimeError("J35 launcher changed; re-inventory before staging")
if PACKAGE.exists() or NEW.exists() or OVERLAY.exists():
    raise FileExistsError("Release/launcher/overlay already exists; never overwrite a checkpoint")
PACKAGE.mkdir()
for name in ("hook", "build-register-a2", "rollback"):
    (PACKAGE/name).mkdir()
for source, destination in (
    (ROOT/"register-a2-hook/kp_mm_stagger_hook.py", PACKAGE/"hook/kp_mm_stagger_hook.py"),
    (ROOT/"build-register-a2/kp_mm_register_a2.so", PACKAGE/"build-register-a2/kp_mm_register_a2.so"),
    (ROOT/"kp_mm_register_a2.cu", PACKAGE/"kp_mm_register_a2.cu"),
    (ROOT/"REGISTER-RELEASE-QUALIFICATION.json", PACKAGE/"qualification.json"),
    (DROPIN, PACKAGE/"rollback/j16.conf.j35"),
    (OLD, PACKAGE/"rollback/serve_c2_j35.sh"),
):
    shutil.copy2(source, destination)
for name, key in (("hook/kp_mm_stagger_hook.py","hook_sha256"),
                  ("build-register-a2/kp_mm_register_a2.so","kernel_library_sha256")):
    if hashlib.sha256((PACKAGE/name).read_bytes()).hexdigest() != qualification[key]:
        raise RuntimeError("Staged payload differs from qualified artifact: "+name)
text = OLD.read_text()
replacements = {
    "set -uo pipefail": "set -uo pipefail\n/usr/bin/sha256sum -c "+str(PACKAGE/"MANIFEST.sha256")+" || exit 1",
    "/logs/c2-j35.log": "/logs/c2-j36-register.log",
    "  PYTHONPATH=": "  DSV4_KP_MM_REGISTER=1 PYTHONPATH="+str(PACKAGE/"hook")+":",
    "KP_A2A_KEY=c2-j35-shardq": "KP_A2A_KEY=c2-j36-register",
}
for old, new in replacements.items():
    if text.count(old) != 1:
        raise RuntimeError("Unrecognised launcher structure: "+old)
    text = text.replace(old,new)
text = text.replace("#!/usr/bin/env bash\n", "#!/usr/bin/env bash\n# J36 register addon: qualified A2, unchanged J35 model/runtime/context/KV/DSpark settings.\n",1)
if text.splitlines()[-1] != OLD.read_text().splitlines()[-1]:
    raise RuntimeError("Serving command changed unexpectedly")
with NEW.open("x") as stream:
    stream.write(text)
NEW.chmod(0o755)
overlay = "\n".join((
    "# Qualified register-only addon under the existing K160 cutover authorization.",
    "# Rollback removes only this owned overlay; original j16.conf and J35 assets remain intact.",
    "[Service]", "Environment=LOG="+str(BASE/"logs/c2-j36-register.log"), "ExecStart=",
    "ExecStart=/usr/bin/flock --no-fork --nonblock /tmp/dsv4-v620-performance.lock /bin/bash "+str(NEW), ""))
(PACKAGE/"j36-register.conf").write_text(overlay)
metadata = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    release="J36 register-only addon", base_deployment_artifact_commit="5595d26dbe01251b9d1779f33bb008d363f0bdbb",
    runtime="/opt/deepseek-v41/model-storage/dsv4-j35-runtime", launcher=str(NEW), overlay=str(OVERLAY),
    original_launcher=str(OLD), original_dropin=str(DROPIN),
    original_dropin_sha256=hashlib.sha256(DROPIN.read_bytes()).hexdigest(),
    preserved=dict(model="K160",tp=4,max_model_len=204800,max_num_seqs=4,max_num_batched_tokens=512,
        kv_cache_memory_bytes_per_gpu=3000000000,speculative_tokens=3,prefix_cache=True),
    enabled_change="DSV4_KP_MM_REGISTER=1; hardened exact register kernel; unchanged GPU arithmetic from qualified A1",
    dense_prototype_included=False, context450k_enabled=False, build_does_not_change_live_service=True,
    activation_evidence=str(ROOT/"REGISTER-DEPLOYMENT-STATE.json"),
    rollback="Stop C2, remove only the matching j36-register.conf overlay, daemon-reload and start C2; all J35 assets retained.")
(PACKAGE/"RELEASE.json").write_text(json.dumps(metadata,indent=2))
files = {path:hashlib.sha256(path.read_bytes()).hexdigest() for path in PACKAGE.rglob("*") if path.is_file()}
files[NEW] = hashlib.sha256(NEW.read_bytes()).hexdigest()
for line in (KP/"prod-j35/MANIFEST.sha256").read_text().splitlines():
    expected, name = line.split(None,1)
    path = Path(name.strip())
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise RuntimeError("Existing J35 rollback dependency changed: "+str(path))
    files[path] = expected
for path in (DROPIN, KP/"prod-j28/kp_mm_stagger_hook.py", KP/"kp_mm/build/as1/kp_mm_as1.so",
             Path("/opt/deepseek-v41/model-storage/dsv4-j35-runtime/vllm/_C_stable_libtorch.abi3.so")):
    files[path] = hashlib.sha256(path.read_bytes()).hexdigest()
(PACKAGE/"MANIFEST.sha256").write_text("".join(digest+"  "+str(path)+"\n" for path,digest in sorted(files.items())))
print(json.dumps(dict(package=str(PACKAGE),files=len(files),launcher_sha256=files[NEW],
    manifest_sha256=hashlib.sha256((PACKAGE/"MANIFEST.sha256").read_bytes()).hexdigest(),live_service_changed=False)),flush=True)
