"""Final reporting only: verify recovery; preserve both failed startup attempts."""
import datetime
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parent
HERE = ROOT / "worktree/j46"
KP = ROOT.parent
OUT = HERE / "attempt"
sys.path.insert(0,str(KP / "release"))
sys.path.insert(0,str(KP))
import deploy_k160 as d
import driver_vram


def load(path): return json.loads(path.read_text())
def save(path,value): path.write_text(json.dumps(value,indent=2)+"\n")


archive = ROOT / "retry-02-before-final"
archive.mkdir(exist_ok=True)
for name in ("J46-REPORT.md","J46-EVIDENCE.sha256","attention-stage-timing.json","csr-coverage.json",
             "production-health.json","instrumentation-validation.json","retry-run-state.json","retry-setup.json","execution-result.json","checkpoint.json"):
    if not (archive / name).exists(): shutil.copyfile(ROOT/name,archive/name)
server = (OUT / "server.log").read_text()
assert "Canonical attention scope must execute eagerly" in server
assert "ipc path " not in server or "is longer than" not in server
assert not (OUT / "requests.json").exists()
observations = [p for p in (OUT / "evidence").glob("prefill*-step*-pid*.json") if "-csr" not in p.name]
assert not observations, "Partial observations need explicit analysis before reporting"
recovery = load(OUT / "recovery.json")
state = load(OUT / "state.json")
assert recovery["j40_health_http"] == 200 and state["j40_restored"] and not state["restoration_armed"]
cleanup = recovery["ipc_cleanup"]
assert cleanup["removed_attempt_owned_directory"] and not Path(cleanup["path"]).exists()
current = d.verify_deployment()
assert current["phase_a"]["identities"] == recovery["verification"]["phase_a"]["identities"]
assert not d.foreign_gpu_processes()
d.run(["sha256sum","-c",str(KP / "release/MANIFEST.sha256")])
d.run(["sha256sum","-c","/opt/deepseek-v41/kernels/prod-j36-register/MANIFEST.sha256"])
d.run(["sha256sum","-c",str(ROOT / "J46-INSTRUMENTATION.sha256")])
setup = load(ROOT / "retry-setup.json")
for path,digest in setup["unchanged_attention_source_sha256"].items():
    assert d.sha(path) == digest
for row in load(HERE / "runtime-source-manifest.json"):
    assert d.sha(row["copy"]) == row["sha256"]
for row in load(KP / "j45-20261117/sealed-j40/baseline.json")["sources"]:
    assert d.sha(row["source"]) == row["sha256"]
ipc = load(ROOT / "retry-ipc-preflight-before-stop.json")
assert ipc["passed"] and ipc["max_actual_path_bytes"] < ipc["platform_limit_bytes"]
base_tests, ipc_tests = load(ROOT / "instrumentation-validation.json"),load(ROOT / "ipc-validation.json")
assert base_tests["passed"] and base_tests["tests"] == 33 and ipc_tests["passed"] and ipc_tests["tests"] == 12
for path,digest in ipc_tests["source_sha256"].items(): assert d.sha(path) == digest
main = int(d.run(["systemctl","--user","show","dsv4-c2","-p","MainPID","--value"]).stdout.strip())
locks = json.loads(d.run(["lslocks","--json","--output","PID,PATH"]).stdout)["locks"]
assert any(row.get("pid") == main and row.get("path") == "/tmp/dsv4-v620-performance.lock" for row in locks)
kfd = []
for pid in Path("/sys/class/kfd/kfd/proc").iterdir():
    cgroup = (Path("/proc")/pid.name/"cgroup").read_text()
    assert "dsv4-c2.service" in cgroup
    kfd.append(dict(pid=int(pid.name),cgroup=cgroup.strip()))
units = d.run(["systemctl","--user","show","j46-profile","j46-recover","dsv4-c2","-p","Id","-p","ActiveState","-p","SubState","-p","MainPID","-p","Result"]).stdout
(OUT / "final-unit-state.txt").write_text(units)
assert d.run(["systemctl","--user","show","j46-profile","-p","MainPID","--value"]).stdout.strip() == "0"
assert d.run(["systemctl","--user","show","j46-recover","-p","MainPID","--value"]).stdout.strip() == "0"
(OUT / "unit-journal.txt").write_text(d.run(["journalctl","--user","-u","j46-profile","-u","j46-recover","--since","2026-11-17 18:40:42 UTC","--no-pager"]).stdout)
telemetry = dict(samples=0,partial_lines=0,gpus={},scope="Model startup/dummy warmup/capture attempt only; NOT representative prefill or attention bandwidth")
for line in (OUT / "driver-utilisation.jsonl").read_text().splitlines():
    try: sample=json.loads(line)
    except ValueError:
        telemetry["partial_lines"]+=1
        continue
    telemetry["samples"]+=1
    for gpu in sample["gpus"]:
        row=telemetry["gpus"].setdefault(gpu["pci"],dict(peak_driver_used_bytes=0,max_gpu_busy_percent=None))
        row["peak_driver_used_bytes"]=max(row["peak_driver_used_bytes"],gpu["driver_used_bytes"])
        if gpu.get("gpu_busy_percent") is not None:
            row["max_gpu_busy_percent"]=max(row["max_gpu_busy_percent"] or 0,gpu["gpu_busy_percent"])
save(OUT / "startup-telemetry-summary.json",telemetry)
verified=datetime.datetime.fromtimestamp(recovery["verified_utc"],datetime.timezone.utc).isoformat()
cause="During PIECEWISE graph capture the unchanged diagnostic _o_proj wrapper re-entered canonical_moe_reduce.projection, which requires eager execution and raised on all four workers."
mechanism="observer.py creates the method wrapper without functools.wraps/__wrapped__. stagej_graph_install._permit_scope uses getattr(wrapped,'__wrapped__',wrapped) to unwrap the canonical guard. The diagnostic wrapper hides that link, so graph-safe forward calls diagnostic wrapper -> canonical guarded projection instead of the underlying projection. Confirmed by source and exception call chain; no fix applied."
result=dict(status="FAILED_WITH_J40_RESTORED",attempt="retry-02",total_authorised_startups=2,
    ipc_fix="CONFIRMED:55-byte source-generated paths, real CPU binds and runtime progressed to four TP workers/weight load/capture",
    ipc_preflight=ipc,temporary_directory_cleanup=cleanup,base_cpu_tests=33,ipc_cpu_tests=12,
    failure=load(OUT / "failure.json"),root_cause=cause,source_mechanism=mechanism,
    source_references=["runtime-site/j46_diagnostics/observer.py:method wrapping in install_attention", "/opt/deepseek-v41/splitk/stagej_graph_install.py:14-28", "/opt/deepseek-v41/splitk/canonical_moe_reduce.py:103-111"],
    diagnostic_worker_pids=[2822675,2822676,2822677,2822678],model_weights_loaded=True,
    graph_capture_completed=False,requested_8k_warmup_completed=False,reference_profile_pairs_completed=0,
    attention_timing_observations=0,csr_observations=0,numerical_comparison="NOT RUN",
    attention_stage_ms=None,gather_materialisation_ms=None,csr_coverage=None,csr_duplication=None,
    avoidable_traffic_bytes=None,end_to_end_improvement_ceiling_pct=None,
    J47_decision="UNRESOLVED; implementation not justified by new measured performance evidence",
    attention_instrumentation_changed=False,numerical_runtime_or_policy_changed=False,
    recovery="AUTOMATIC_VERIFIED",recovery_verified_utc=verified,production_main_pid=main,
    startup_telemetry=telemetry,further_retries=0)
save(ROOT / "execution-result.json",result)
for name in ("attention-stage-timing.json","csr-coverage.json"):
    value=load(ROOT / name)
    value.update(status="UNRESOLVED_GRAPH_CAPTURE_STARTUP_FAILURE",measured=False,observations=[],
        retry_attempt="retry-02",reason=cause,failure_evidence="execution-result.json")
    save(ROOT / name,value)
base_tests.update(status="CPU_TESTS_PASSED_GPU_STARTUP_FAILED_GRAPH_SCOPE",ipc_regression_tests=12,total_cpu_tests=45,
    ipc_preflight_passed=True,gpu_measurement_authorised=True,gpu_startup_attempted=True,
    gpu_tests_run=True,gpu_test_outcome="FAILED_DURING_GRAPH_CAPTURE",gpu_measurements_completed=False,
    recovery_live_gpu_tested=True,runtime_started_successfully=False,
    attention_instrumentation_unchanged=True,execution_evidence="execution-result.json",
    validation_gap="CPU passthrough tests did not establish compatibility with Stage J single-link graph-safe unwrapping; no attention instrumentation changes made in this retry")
save(ROOT / "instrumentation-validation.json",base_tests)
rollback=d.verify_rollback_readiness()
assert rollback["passed"]
save(ROOT / "production-health.json",dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
    production="J40_RESTORED_UNCHANGED",health_http=200,service=d.service_state(),main_pid=main,
    verification=current,gpu_lock_owner=main,kfd_clients=kfd,no_J46_gpu_processes=True,
    original_j40_source_hashes_verified=42,j36_sealed_manifest_verified=True,
    attention_sources_unchanged=True,private_retry_tmp_removed=True,rollback_readiness=rollback,
    driver_memory_now=driver_vram.snapshot(),recovery_evidence="worktree/j46/attempt/recovery.json"))
run_state=load(ROOT / "retry-run-state.json")
run_state.update(status="FAILED_WITH_J40_RESTORED",final_main_pid=0,root_cause=cause,
    recovery_verified_utc=verified,next="STOP: retry budget exhausted; no further GPU attempt or instrumentation change")
save(ROOT / "retry-run-state.json",run_state)
setup.update(status="RETRY_EXECUTED_FAILED_GRAPH_CAPTURE",private_temporary_directory_removed=True)
save(ROOT / "retry-setup.json",setup)
checkpoint=load(ROOT / "checkpoint.json")
checkpoint.update(phase="FAILED WITH J40 RESTORED",authorised_retry_consumed=True,gpu_jobs_started=2,
    profiling_observations=0,ipc_repair_passed=True,cpu_tests=45,next="No automatic retry; see execution-result.json")
save(ROOT / "checkpoint.json",checkpoint)
report=f'''# J46 retry — FAILED WITH J40 RESTORED

## Final result

The authorised additional attempt was executed. **The IPC repair succeeded**, but the preserved diagnostic wrappers failed during model graph capture. The experiment did not complete and no representative attention measurements were collected. Per instruction, no further startup attempt or instrumentation change was made.

## IPC repair and regression evidence — CONFIRMED

- Short private directory `/tmp/j46r-k_3bi7_p`, owner-only0700. TMPDIR/TMP/TEMP/VLLM_RPC_BASE_PATH were explicitly propagated; the original numerical command/flags were preserved.
- The actual cloned vLLM UUID constructor generated **55-byte** paths against the actual ZeroMQ **107-byte** limit.
- Real ZeroMQ binds for13 source-derived engine/worker roles in each of four isolated CPU child processes, plus multiprocessing AF_UNIX listener binds, passed without importing torch.
- **33 original tests +12 IPC regressions passed**: long paths, runtime suffixes, UTF-8 byte count, worker names, ownership, child environment, fail-before-stop, safe cleanup and early-child-exit detection.
- Four actual TP workers `{', '.join(map(str,result['diagnostic_worker_pids']))}` started, loaded weights and reached PIECEWISE graph capture. The former IPC error did not recur.

## Exact new failure — CONFIRMED

`RuntimeError: Canonical attention scope must execute eagerly` was raised on all four workers during capture. The call chain in `worktree/j46/attempt/server.log` is:

`observer.forward -> rocm.forward -> stagej_graph_install.forward -> observer.wrapped -> canonical_moe_reduce.projection:111`.

{mechanism}

The guard was **not** disabled, graph/eager configuration was not changed, and no kernel, policy, quantisation, index ordering or HC-head behaviour was modified. Existing attention instrumentation stayed byte-identical. This is a diagnostic-hook composition failure, not a measured numerical mismatch or a performance result.

## Requested measurements

| Metric | Actual outcome |
|---|---|
| Inclusive attention critical path | UNRESOLVED — capture failed before workload |
| CSR/index preparation | UNRESOLVED |
| KV gather/materialisation | UNRESOLVED |
| Sparse-kernel execution time | UNRESOLVED |
| 32K/131K end-to-end prefill | NOT RUN |
| Complete-prefix CSR coverage, aliases, duplication/reuse | NOT COLLECTED |
| Reference/profile numerical comparison | NOT RUN |
| Avoidable KV traffic / realistic end-to-end ceiling | UNRESOLVED |
| >=3% gain / J47 justification | Not established; no implementation justified from this attempt |

`startup-telemetry-summary.json` contains **{telemetry['samples']}** actual passive samples from weight loading/dummy warmup/capture attempt. These are not attention-stage timings, representative prefill peaks, or memory-bandwidth measurements. No logical-row reduction was converted into a traffic/speedup claim. Historical J36 percentages were not used as J40 measurements.

## Recovery and production — CONFIRMED

- Independent recovery verified at **{verified}**. J40 is active with **HTTP200**, four TP workers, model **dsv4-flash**, context **204800**.
- J40 main PID/GPU-lock owner **{main}**, workers **{', '.join(current['phase_a']['identities'])}**.
- Original J40 release/launcher/drop-ins/library/policy,42 preserved asset hashes, all3287 cloned numerical files and sealed J36 manifest reverified.
- Only the owned retry temporary directory was removed; no external directory/socket was cleaned. No J46 GPU processes remain. Diagnostic unit is failed/inactive for audit; recovery unit completed successfully.

## Evidence and disposition

Attempt one, its137-byte IPC failure, exact old helper sources/hash proofs and original reports are preserved under `attempt-01-records/`. Retry raw logs, failure/state, passive telemetry, worker binding records and recovery are under `worktree/j46/attempt/`. Prior readiness/source methodology remains in `pre-execution/J46-REPORT.md`; pre-final retry metadata is in `retry-02-before-final/`.

Machine-readable outcome: `execution-result.json`; IPC proof: `retry-ipc-preflight-before-stop.json`; final health: `production-health.json`; code/runtime pins: `J46-INSTRUMENTATION.sha256`; all evidence: `J46-EVIDENCE.sha256`.

**Stopped as instructed after the second startup failure, with J40 restored.** Before any separately authorised future GPU attempt, the diagnostic wrappers would need graph-safe composition preserving the original unwrapping contract. That change is not implemented here. J47 performance work remains UNRESOLVED, not demonstrated worthwhile or disproved.
'''
(ROOT / "J46-REPORT.md").write_text(report)
files=[p for p in ROOT.rglob("*") if p.is_file() and "__pycache__" not in p.parts
       and not (p.is_relative_to(HERE / "runtime") or p.is_relative_to(HERE / "runtime-state") or ".git" in p.parts)
       and (p.is_relative_to(HERE) or not p.is_relative_to(ROOT / "worktree"))
       and p != ROOT / "J46-EVIDENCE.sha256"]
# Numerical runtime/cache bulk are represented by their immutable per-file/source
# manifests; don't rehash them into thousands of duplicate top-level entries.
(ROOT / "J46-EVIDENCE.sha256").write_text("".join(f"{d.sha(p)}  {p}\n" for p in sorted(set(files))))
d.run(["sha256sum","-c",str(ROOT / "J46-EVIDENCE.sha256")])
print(json.dumps(dict(status=result["status"],ipc_repair_passed=True,cpu_tests=45,
    profiling_observations=0,j40_health=200,workers=4,private_tmp_removed=True,
    telemetry=telemetry,evidence_files=len(set(files))),indent=2))
