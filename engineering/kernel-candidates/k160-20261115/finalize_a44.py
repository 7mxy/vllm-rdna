"""Validate accepted A44 against the live service and seal final evidence. No GPU work."""
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "deploy-a44"
sys.path.insert(0, str(ROOT / "release"))
import deploy_k160 as d


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def preserve(path, data):
    if path.exists():
        assert path.read_bytes() == data, "Existing immutable evidence differs: " + str(path)
    else:
        with path.open("xb") as stream:
            stream.write(data)


report = load(OUT / "deployment.json")
accepted = load(OUT / "accepted.json")
assert report["deployed"] and report["post_wait_health"]
assert accepted["report"] == str(OUT / "deployment.json")
assert report["smoke"]["teacher85"]["all_exact"] and report["smoke"]["tools"]["all_ok"]
assert report["smoke"]["prefill_8k_tok_s"] > 0 and report["smoke"]["decode"]["decode_tok_s"] > 0
assert report["rollback_readiness"]["passed"]
startup = report["verify"]["phase_a"]
execution = report["activation"]["phase_c"]
d.workers.validate(execution, d.workers.policy_keys(), startup, report["activation"]["workload"])
assert all(row["recording_selected"] == 0 for row in execution["workers"].values())
current = d.verify_deployment()
assert current["phase_a"]["identities"] == report["final_verify"]["phase_a"]["identities"] == startup["identities"]
state = d.service_state()
assert state["ActiveState"] == "active" and state["SubState"] == "running"
assert state["InvocationID"] == report["new_service"]["InvocationID"]
assert d.sha(d.DROPIN_LIVE) == report["release"]["dropin_sha256"]
assert d.sha(report["release"]["launcher"]) == report["release"]["launcher_sha256"]
execstart = d.run(["systemctl", "--user", "show", "dsv4-c2", "-p", "ExecStart"]).stdout
assert report["release"]["launcher"] in execstart
assert not d.foreign_gpu_processes()
d.run(["sha256sum", "-c", str(d.ROOT / "MANIFEST.sha256")])
rollback = d.verify_rollback_readiness()
assert rollback["passed"]
cpu = load(d.ROOT / "acceptance-cpu-tests.json")
assert cpu["passed"] and cpu["tests"] == 21
counts = {pid: {key: row["counts"][key] for key in sorted(d.workers.M126)}
          for pid, row in execution["workers"].items()}
save(OUT / "final-live-verification.json", dict(
    verified_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    service=state, execstart=execstart.strip(), verification=current,
    rollback_readiness=rollback, foreign_gpu_processes=[]))

audit_bytes = (ROOT / "audit.json").read_bytes()
archive = OUT / "qualification-audit-at-deploy.json"
if hashlib.sha256(audit_bytes).hexdigest() == report["qualification_audit_sha256"]:
    preserve(archive, audit_bytes)
else:
    assert d.sha(archive) == report["qualification_audit_sha256"]
preserve(OUT / "prior-final-status.json", (ROOT / "FINAL-STATUS-20261117.json").read_bytes())
audit = load(archive)
assert audit["passed"] and all(gate["passed"] for gate in audit["gates"].values())
audit["gates"]["G2"]["production_evidence"] = "deploy-a44/worker-execution.json"
audit["gates"]["G3"]["production_teacher85"] = report["smoke"]["teacher85"]
audit["gates"]["G4"]["production_tools"] = report["smoke"]["tools"]
audit["gates"]["G6"]["production_rollback_readiness"] = rollback
audit["production_acceptance"] = dict(passed=True, attempt="deploy-a44",
    accepted_utc=accepted["accepted_utc"], evidence="deploy-a44/deployment.json",
    live_verification="deploy-a44/final-live-verification.json", cpu_tests=21,
    startup_passed=True, execution_passed=True, m126_counts=counts,
    numerical="85-position teacher bitwise PASS; A40 near200K reused unchanged",
    tools="PASS", prefill_smoke_tok_s=report["smoke"]["prefill_8k_tok_s"],
    decode_smoke_tok_s=report["smoke"]["decode"]["decode_tok_s"],
    rollback_verified=True, blockers=[])
save(ROOT / "audit.json", audit)
status = dict(production_status="J40_DEPLOYED_VERIFIED", release=report["release"],
    accepted_utc=accepted["accepted_utc"], current_service=state,
    lan_health_http=200, workers=4, model="dsv4-flash", max_model_len=204800,
    worker_identities=current["phase_a"]["identities"], m126_counts=counts,
    correctness="PASS", production_smoke=report["smoke"],
    reused_evidence=dict(near200k="A40 PASS", capacity="A40 four requests/no preemptions PASS",
        decode_parity="A40 versus A38 PASS", memory="A40 unchanged sampled envelope"),
    matched_prefill=load(ROOT / "register-a41/audit.json")["gates"]["G5_performance"],
    activation_root_cause="A43 assumed prompt/TP. Dense rows are not TP-sharded; DSpark512-2=510 target rows; chunk128*3+126, versus504->128*3+120.",
    corrected_workload="Exact A40 8192-token warmup, eight generated tokens, identical prompt-ID SHA; six fresh eager shapes on each current worker",
    activation_analysis="A44-ACTIVATION-ANALYSIS.json", cpu_tests=21,
    rollback_readiness=rollback, outstanding_blockers=[],
    audit="audit.json", deployment="deploy-a44/deployment.json",
    release_manifest="release/MANIFEST.sha256", evidence_manifest="FINAL-EVIDENCE-A44.sha256")
save(ROOT / "FINAL-STATUS-20261117.json", status)
files = [ROOT / name for name in ("audit.json", "FINAL-STATUS-20261117.json", "deploy-a44.log",
    "register-a41/audit.json", "FINAL-AUDIT-20261117.json", "A44-ACTIVATION-ANALYSIS.json",
    "release/MANIFEST.sha256", "release/RELEASE.json", "release/ROLLBACK-J36.json",
    "release/acceptance-cpu-tests.json", "finalize_a44.py")]
for directory in (OUT, ROOT / "deploy-a44-teacher59k", ROOT / "deploy-a44-supervisor-selftest"):
    files += sorted(p for p in directory.rglob("*") if p.is_file())
manifest = ROOT / "FINAL-EVIDENCE-A44.sha256"
manifest.write_text("".join(f"{d.sha(p)}  {p}\n" for p in files))
d.run(["sha256sum", "-c", str(manifest)])
print(json.dumps(dict(production="J40", lan_health=200, workers=4, m126_counts=counts,
    teacher85_exact=True, tools=True, prefill8k=report["smoke"]["prefill_8k_tok_s"],
    decode_smoke=report["smoke"]["decode"]["decode_tok_s"], rollback_ready=True,
    evidence_files=len(files)), indent=2))
