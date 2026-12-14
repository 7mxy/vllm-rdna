"""CPU-only final verification and explicit unmeasured evidence, not a GPU job."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
HERE = ROOT / "worktree/j46"
KP = ROOT.parent
sys.path.insert(0,str(KP / "release"))
sys.path.insert(0,str(KP))
import deploy_k160 as d
import driver_vram


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(name, record):
    (ROOT / name).write_text(json.dumps(record,indent=2)+"\n")


assert not (ROOT / "MAINTENANCE-AUTHORISED.json").exists(), "Do not conflate CPU preparation with an authorised run"
assert not (HERE / "attempt").exists(), "Unexpected experiment state; inspect instead of overwriting"
validation = json.loads((ROOT / "instrumentation-validation.json").read_text())
assert validation["passed"] and validation["tests"] == 33 and not validation["torch_imported"]
for path, digest in validation["source_sha256"].items():
    assert sha(path) == digest, "CPU-tested source changed: "+path
for path in HERE.rglob("*.py"):
    if "runtime" not in path.relative_to(HERE).parts:
        ast.parse(path.read_text(),filename=str(path))
verify = subprocess.run(["systemd-analyze","--user","verify",str(ROOT / "j46-profile.service"),str(ROOT / "j46-recover.service")],
                        capture_output=True,text=True,timeout=30,check=True)
validation.update(unit_syntax_verified=True,unit_verify_stdout=verify.stdout,unit_verify_stderr=verify.stderr,
    recovery_live_gpu_tested=False, runtime_import_gpu_tested=False, units_installed_by_this_task=False,
    event_pairs_per_admitted_step_cap=384, admitted_steps_per_case=2,
    timing_scope="all43 target-prefill layer outer/stage boundaries; full-prefix coverage only layers2/3/42",
    service_or_gpu_mutation_in_cpu_tests=False)
save("instrumentation-validation.json",validation)
copies = json.loads((HERE / "runtime-source-manifest.json").read_text())
for row in copies:
    assert sha(row["source"]) == row["sha256"] == sha(row["copy"]), "Numerical runtime differs"
baseline = json.loads((KP / "j45-20261117/sealed-j40/baseline.json").read_text())
for row in baseline["sources"]:
    assert sha(row["source"]) == row["sha256"], "Production baseline asset changed"
d.run(["sha256sum","-c",str(KP / "release/MANIFEST.sha256")])
d.run(["sha256sum","-c","/opt/deepseek-v41/kernels/prod-j36-register/MANIFEST.sha256"])
current = d.verify_deployment()
state = d.service_state()
assert state["InvocationID"] == baseline["service"]["InvocationID"]
assert current["phase_a"]["identities"] == baseline["live_verification"]["phase_a"]["identities"]
assert not d.foreign_gpu_processes()
rollback = d.verify_rollback_readiness()
assert rollback["passed"]
save("production-health.json",dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
    production="J40_UNCHANGED",health_http=200,service=state,verification=current,
    production_restarted=False,gpu_jobs_started=0,maintenance_authorised=False,
    same_worker_identities=True, original_j40_source_hashes_verified=42,
    cloned_runtime_files_verified=len(copies),sealed_j36_manifest_verified=True,
    ownership="Exclusive lock remains with J40; no foreign KFD clients",driver_memory=driver_vram.snapshot(),
    rollback_readiness=rollback))
save("attention-stage-timing.json",dict(status="UNRESOLVED_NO_AUTHORISED_MAINTENANCE_WINDOW",
    measured=False,observations=[],index_CSR_preparation_ms=None,kv_address_translation_ms=None,
    gather_dequant_materialisation_ms=None,sparse_attention_ms=None,synchronisation_ms=None,
    inclusive_attention_ms=None,attention_share_of_J40_prefill=None,
    eliminate_all_materialisation_end_to_end_ceiling_pct=None,J47_justified=None,
    limitations=["No GPU timings collected", "Address translation/dequant/materialisation fused",
        "Sink/accumulation fused inside sparse kernel", "Indexer-only and graph-replay internal attribution unresolved",
        "Sample-step union share is not full-request wall-time attribution",
        "Prepared sources/test results are not hardware validation"],
    planned_cases=[dict(tokens=32768,reference_iterations=1,instrumented_iterations=1,steps=[40,41]),
                   dict(tokens=131072,reference_iterations=1,instrumented_iterations=1,steps=[220,221])],
    warmup_requests=1,warmup_tokens=8192,automatic_200k=False))
save("csr-coverage.json",dict(status="UNRESOLVED_NO_AUTHORISED_MAINTENANCE_WINDOW",measured=False,
    records=[],consumed_CSR_entries=None,unique_logical_rows=None,duplicate_references=None,
    coverage=None,duplication=None,materialized_rows=None,physical_rows=None,
    requested_bytes=None,actual_DRAM_bytes=None,adjacent_query_reuse=None,
    planned_layers=[dict(layer=2,compression=4),dict(layer=3,compression=128),dict(layer=42,compression=4)],
    full_consumed_prefix_required=True,zero_denominator="null",
    indices_reordered_or_deduplicated_for_computation=False,
    traffic_caveat="Requested logical bytes/assumed cache-line footprint are not measured traffic"))
checkpoint = json.loads((ROOT / "checkpoint.json").read_text())
checkpoint.update(phase="READY FOR MAINTENANCE WINDOW",gpu_jobs_started=0,cpu_tests=33,
    workspace_branch="research/j46-attention-diagnostics-20261117",runtime_files=len(copies),
    next="Wait for explicit new user-authorised window; never auto-start/link prepared units or fabricate authorisation. See J46-REPORT.md execution plan.")
save("checkpoint.json",checkpoint)
code = sorted(p for p in HERE.rglob("*.py") if "runtime" not in p.relative_to(HERE).parts and "__pycache__" not in p.parts)
code += sorted((HERE / "runtime-site").rglob("*.txt")) + sorted((HERE / "runtime-site").rglob("METADATA"))
code += [ROOT / "j46-profile.service",ROOT / "j46-recover.service",HERE / "runtime-command.json",HERE / "preservation.json",HERE / "runtime-source-manifest.json"]
instrumentation = ROOT / "J46-INSTRUMENTATION.sha256"
instrumentation.write_text("".join(f"{sha(path)}  {path}\n" for path in code))
files = code + [ROOT / name for name in ("J46-REPORT.md","attention-stage-timing.json","csr-coverage.json",
    "instrumentation-validation.json","production-health.json","qwen-review.json","checkpoint.json",
    "J46-INSTRUMENTATION.sha256","finalize_preparation.py")]+[HERE / "cache-seed.json"]
manifest = ROOT / "J46-EVIDENCE.sha256"
manifest.write_text("".join(f"{sha(path)}  {path}\n" for path in files))
d.run(["sha256sum","-c",str(manifest)])
print(json.dumps(dict(status="READY FOR MAINTENANCE WINDOW",cpu_tests=33,production_health=200,
    workers=4,runtime_files_verified=len(copies),gpu_jobs_started=0,evidence_files=len(files)),indent=2))
