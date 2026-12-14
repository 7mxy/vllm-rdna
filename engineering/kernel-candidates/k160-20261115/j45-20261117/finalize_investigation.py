"""Seal evidence-only decision after verifying unchanged original J40 and J36."""
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
KP = ROOT.parent
sys.path.insert(0, str(KP / "release"))
import deploy_k160 as d


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(name, value):
    (ROOT / name).write_text(json.dumps(value, indent=2) + "\n")


baseline = json.loads((ROOT / "sealed-j40/baseline.json").read_text())
for row in baseline["sources"]:
    assert sha(row["source"]) == row["sha256"], "Production source changed: " + row["source"]
    assert sha(ROOT / "sealed-j40" / row["copy"]) == row["sha256"]
for line in (ROOT / "sealed-j40/MANIFEST.sha256").read_text().splitlines():
    digest, name = line.split(None, 1)
    assert sha(ROOT / "sealed-j40" / name.strip()) == digest
d.run(["sha256sum", "-c", str(KP / "release/MANIFEST.sha256")])
d.run(["sha256sum", "-c", "/opt/deepseek-v41/kernels/prod-j36-register/MANIFEST.sha256"])
current = d.verify_deployment()
state = d.service_state()
assert state["InvocationID"] == baseline["service"]["InvocationID"]
assert current["phase_a"]["identities"] == baseline["live_verification"]["phase_a"]["identities"]
assert current["lan_health"] and not d.foreign_gpu_processes()
rollback = d.verify_rollback_readiness()
assert rollback["passed"]
now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
save("final-health.json", dict(utc=now, lan_health_http=200, service=state,
    verification=current, same_invocation_and_workers=True, original_and_snapshot_hashes_match=True,
    sealed_j36_manifest_verified=True, rollback_readiness=rollback, foreign_gpu_processes=[],
    production_restarts_by_j45=0, gpu_experiments=0))
decision = dict(completed_utc=now, decision="NO_JUSTIFIED_CANDIDATE", production="J40_UNCHANGED_HEALTHY",
    final_health_http=200, workers=4, model="dsv4-flash", max_model_len=204800,
    report="J45-REPORT.md", findings="qwen-review.json", timings="timing-evidence.json",
    optimisation_candidates="Three HYPOTHESIS families; no supported exact transformation with convincing >=3% benefit/risk",
    implementation=None, candidate_branch_or_worktree=None, candidate_tests="NOT APPLICABLE",
    matched_j40_j45_measurements="NOT RUN", numerical_result="No new arithmetic; original qualified J40 unchanged",
    expected_j45_gain_131k="UNKNOWN, not measured", expected_j45_gain_200k="UNKNOWN, not measured",
    qwen_agents=1, gpu_windows=0, promotion=False,
    next_experiment="Bounded attention gather/metadata/sparse substage and referenced-row coverage trace at a planned maintenance/validation opportunity or on safe spare hardware; do not restart solely for exploration",
    j40_and_j36_rollback_preserved=True)
save("decision.json", decision)
checkpoint = json.loads((ROOT / "checkpoint.json").read_text())
checkpoint.update(phase="COMPLETE: explicit no-justified-candidate branch", qwen_status="COMPLETED",
                  next="None in this assignment; see ranked report and recommended next discriminator",
                  final_health="final-health.json", final_decision="decision.json")
save("checkpoint.json", checkpoint)
files = sorted(path for path in ROOT.rglob("*")
               if path.is_file() and path.name != "evidence-manifest.sha256" and "__pycache__" not in path.parts)
(ROOT / "evidence-manifest.sha256").write_text("".join(f"{sha(path)}  {path}\n" for path in files))
d.run(["sha256sum", "-c", str(ROOT / "evidence-manifest.sha256")])
print(json.dumps(dict(decision=decision["decision"], j40_health=200, workers=4,
    original_source_hashes_verified=len(baseline["sources"]), no_restart=True,
    rollback_ready=True, evidence_files=len(files)), indent=2))
