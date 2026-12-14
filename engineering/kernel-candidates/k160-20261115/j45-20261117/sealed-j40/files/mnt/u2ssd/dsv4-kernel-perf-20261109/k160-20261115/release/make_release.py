"""Stage the deployable K160 dense2D launcher, drop-in, manifest and release record.

Stage mode (default) writes only under this release directory. Activation is a
separate, explicit step after every qualification gate passes.
"""
import hashlib
import json
from pathlib import Path
import shutil
import sys

import launcher_build

ROOT = Path(__file__).resolve().parent
KP = ROOT.parent
SITE = ROOT / "site"
SEALED = Path("/opt/deepseek-v41/build-history/rocm10/phase-c2/serve_c2_j36_register.sh")
SEALED_SHA = "f2e1514b5d5da718392542a9899309ccd1938c2d84dd68e5c51a36f5ed57e537"
LAUNCHER = ROOT / "serve_c2_k160_dense2d.sh"
DROPIN_STAGED = ROOT / "j40-k160-dense2d.conf"
DROPIN_LIVE = Path("/opt/deepseek-v41/host/.config/systemd/user/dsv4-c2.service.d/j40-k160-dense2d.conf")
PROOF_DIR = Path("/opt/deepseek-v41/build-history/rocm10/phase-c2/j16-prod/k160-proofs")
RELEASE_ID = "k160-dense2d-0.1.0rc1"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if sha(SEALED) != SEALED_SHA:
    raise SystemExit("Sealed J36 launcher changed")

if "--preserve-a42" in sys.argv or "--preserve-a43" in sys.argv:
    previous = 42 if "--preserve-a42" in sys.argv else 43
    archive = KP / f"deploy-a{previous}/release-before-a{previous + 1}"
    archive.mkdir(exist_ok=False)
    for name in ("MANIFEST.sha256", "RELEASE.json", "ROLLBACK-J36.json"):
        shutil.copyfile(ROOT / name, archive / name)
    for name in ("audit.json", "FINAL-STATUS-20261117.json", "FINAL-EVIDENCE-20261117.sha256"):
        shutil.copyfile(KP / name, archive / name)
    if previous == 43:
        shutil.copyfile(KP / "FINAL-EVIDENCE-A43.sha256", archive / "FINAL-EVIDENCE-A43.sha256")

if "--install" in sys.argv:
    if sha(DROPIN_STAGED) != json.loads((ROOT / "RELEASE.json").read_text())["dropin_sha256"]:
        raise SystemExit("Staged drop-in does not match the qualified release record")
    DROPIN_LIVE.write_text(DROPIN_STAGED.read_text())
    print("INSTALLED", DROPIN_LIVE)
    raise SystemExit(0)

text, env = launcher_build.build(SEALED.read_text(), site=SITE, proof_dir=PROOF_DIR)
LAUNCHER.write_text(text)
LAUNCHER.chmod(0o755)

dropin = """# K160 dense2D release %s: native vLLM general plugin, exact qualified arithmetic.
# Rollback: rm this file; systemctl --user daemon-reload; systemctl --user restart dsv4-c2
[Service]
Environment=LOG=/opt/deepseek-v41/build-history/rocm10/phase-c2/logs/c2-k160-dense2d.log
ExecStartPre=/bin/bash -c 'rm -rf %s && mkdir -p %s'
ExecStart=
ExecStart=/usr/bin/flock --no-fork --nonblock /tmp/dsv4-v620-performance.lock /bin/bash %s
ExecStartPost=/bin/bash -c '/opt/deepseek-v41/venv/bin/python -B %s %s 4 300'
# Cutover ownership nonce: k160-dense2d-%s
""" % (RELEASE_ID, PROOF_DIR, PROOF_DIR, LAUNCHER, ROOT / "verify_workers.py", PROOF_DIR,
       hashlib.sha256(text.encode()).hexdigest()[:32])
DROPIN_STAGED.write_text(dropin)

files = sorted([p for p in SITE.rglob("*") if p.is_file()]
               + [p for p in ROOT.glob("*.py") if p.is_file()])
files += [LAUNCHER, DROPIN_STAGED]
(ROOT / "MANIFEST.sha256").write_text("".join("%s  %s\n" % (sha(p), p) for p in files))

release = dict(
    release_id=RELEASE_ID,
    plugin="dsv4_k160_dense2d",
    entry_point_group="vllm.general_plugins",
    entry_point_name="k160_dense2d",
    loading="staged PYTHONPATH package; not installed into the live venv",
    site=str(SITE),
    launcher=str(LAUNCHER),
    launcher_sha256=sha(LAUNCHER),
    dropin_staged=str(DROPIN_STAGED),
    dropin_sha256=sha(DROPIN_STAGED),
    dropin_live=str(DROPIN_LIVE),
    sealed_j36_launcher=str(SEALED),
    sealed_j36_launcher_sha256=SEALED_SHA,
    proof_directory=str(PROOF_DIR),
    kernel_sha256="0037d6c2c88b8f17ad75de79dcf66c04c8b6d74276f0300d7ba4d6992352a418",
    policy_sha256="3fdf7cc14415bd6b7c95b620f82d0142c010782e756730118603e128c24f5ba6",
    kernel_file=str(SITE / "dsv4_k160_dense2d/assets/kp_dense_2d.so"),
    policy_file=str(SITE / "dsv4_k160_dense2d/assets/policy.json"),
    environment_added=env["added_assignments"],
    activation_flag="DSV4_K160_DENSE2D=1",
    default_off=True,
    numerical_policy="original 18 dense2D selections + six M=126 additions; unchanged fallback; HC-head unchanged",
    manifest=str(ROOT / "MANIFEST.sha256"),
    activation="python release/make_release.py --install; systemctl --user daemon-reload; systemctl --user restart dsv4-c2",
    rollback="rm %s; systemctl --user daemon-reload; systemctl --user restart dsv4-c2" % DROPIN_LIVE,
    known_good="sealed J36 register release (prod-j36-register MANIFEST + serve_c2_j36_register.sh)",
)
(ROOT / "RELEASE.json").write_text(json.dumps(release, indent=2))
print("RELEASE_STAGED", json.dumps(dict(launcher=str(LAUNCHER), dropin=str(DROPIN_STAGED),
                                        files=len(files)), indent=2))
