"""Record the failed A43 gate and verified J36 recovery without GPU work."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "release"))
import deploy_k160 as d
import supervised_deploy as supervisor

OUT = ROOT / "deploy-a43"
report = json.loads((OUT / "deployment.json").read_text())
assert report["deployed"] is False and report["rollback"]["health"]
assert supervisor.current_j36(), "Refusing to report healthy recovery without current J36"
assert not (OUT / "accepted.json").exists()
d.run(["sha256sum", "-c", str(d.ROOT / "MANIFEST.sha256")])
d.run(["sha256sum", "-c", "/opt/deepseek-v41/kernels/prod-j36-register/MANIFEST.sha256"])
proofs = OUT / "failed-execution-proofs"
if not proofs.exists():
    shutil.copytree(d.PROOF_DIR, proofs)
counts = {}
for path in sorted(proofs.glob("k160-dense2d-worker-*.json")):
    row = json.loads(path.read_text())
    counts[path.stem.rsplit("-", 1)[1]] = dict(selected=row["selected"], checked=row["checked"],
        mismatches=row["mismatches"], m126={key: row["counts"].get(key, 0) for key in sorted(d.workers.M126)})
blocker = ("A43 Phase A startup passed. The 504-token activation request completed, but did not produce "
           "fresh execution of all six M126 shapes per worker. Latest proofs show only M128 selections, "
           "selected1000/checked18/mismatches0 on every worker. The assumed mapping from a 504-token "
           "API prompt to actual M126 GEMM rows was not established by this workload. Phase C rejected "
           "the missing coverage; numerical/tool/prefill/decode production smoke was not reached. "
           "Automatic J36 rollback succeeded. No second deployment was attempted.")
audit = json.loads((ROOT / "audit.json").read_text())
audit["production_acceptance"] = dict(passed=False, attempt="deploy-a43", blocker=blocker,
    startup_passed=True, execution_passed=False, evidence="deploy-a43/deployment.json",
    cpu_tests="release/acceptance-cpu-tests.json", worker_counts=counts,
    rollback_verified=True)
(ROOT / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
status = dict(updated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    production_status="J36_RESTORED_J40_NOT_DEPLOYED", release_id=report["release"]["release_id"],
    blocker=blocker, deployment="deploy-a43/deployment.json", log="deploy-a43.log",
    cpu_tests=dict(passed=True, count=18, evidence="release/acceptance-cpu-tests.json"),
    acceptance=dict(startup="PASS", execution="FAIL: six M126 shapes absent",
                    production_smoke="NOT RUN", prior_A40_numerical_functional="PASS (reused)"),
    matched_prefill=json.loads((ROOT / "register-a41/audit.json").read_text())["gates"]["G5_performance"],
    worker_execution=counts,
    current_verification=dict(service=d.service_state(), workers=d.workers.identities(),
                              model=d.model_info(), lan_health_http=200,
                              release="sealed J36", dropin_j40_present=d.DROPIN_LIVE.exists()),
    rollback=dict(verified=True, evidence="deploy-a43/recovery.json",
                  procedure=report["rollback_manifest"],
                  sealed_manifest="/opt/deepseek-v41/kernels/prod-j36-register/MANIFEST.sha256"),
    kernel_sha256=d.workers.LIB_SHA, policy_sha256=d.workers.POLICY_SHA,
    release_manifest="release/MANIFEST.sha256", evidence_manifest="FINAL-EVIDENCE-A43.sha256",
    prior_A42_evidence="deploy-a42/release-before-a43 and deploy-a43/previous-worker-proofs")
(ROOT / "FINAL-STATUS-20261117.json").write_text(json.dumps(status, indent=2) + "\n")
files = [ROOT / name for name in ("audit.json", "FINAL-STATUS-20261117.json", "deploy-a43.log",
    "register-a41/audit.json", "FINAL-AUDIT-20261117.json", "release/MANIFEST.sha256",
    "release/RELEASE.json", "release/ROLLBACK-J36.json", "release/acceptance-cpu-tests.json", "finalize_a43.py")]
files += sorted(path for path in OUT.rglob("*") if path.is_file())
(ROOT / "FINAL-EVIDENCE-A43.sha256").write_text("".join(
    f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path}\n" for path in files))
d.run(["sha256sum", "-c", str(ROOT / "FINAL-EVIDENCE-A43.sha256")])
print(json.dumps(dict(production="J36", lan_health=200, workers=len(status["current_verification"]["workers"]),
                      blocker=blocker, evidence_files=len(files)), indent=2))
