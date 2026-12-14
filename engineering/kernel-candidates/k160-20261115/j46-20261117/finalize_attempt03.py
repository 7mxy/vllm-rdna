"""Reporting only: preserve successful capture and failed cache-API prerequisite."""
import datetime
import json
from pathlib import Path
import re
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parent
HERE=ROOT / "worktree/j46"
OUT=HERE / "attempt"
KP=ROOT.parent
sys.path.insert(0,str(KP / "release"))
sys.path.insert(0,str(KP))
import deploy_k160 as d
import driver_vram


def load(path): return json.loads(path.read_text())
def save(path,value): path.write_text(json.dumps(value,indent=2)+"\n")


archive=ROOT / "attempt-03-before-final"
archive.mkdir(exist_ok=True)
for name in ("J46-REPORT.md","J46-EVIDENCE.sha256","execution-result.json","attention-stage-timing.json",
             "csr-coverage.json","instrumentation-validation.json","production-health.json","attempt03-setup.json",
             "attempt03-run-state.json","checkpoint.json"):
    if not (archive/name).exists(): shutil.copyfile(ROOT/name,archive/name)
server=(OUT / "server.log").read_text()
assert re.search(r"Capturing CUDA graphs \(PIECEWISE\):\s*100%[^\n]*6/6",server)
assert "Application startup complete." in server
assert 'POST /reset_prefix_cache HTTP/1.1" 404' in server
assert "Canonical attention scope must execute eagerly" not in server
failure=load(OUT / "failure.json")
assert failure["error_type"]=="HTTPError" and "404" in failure["error"]
assert not (OUT / "requests.json").exists()
assert not list((OUT / "evidence").glob("prefill*-step*-pid*.json"))
activation=load(OUT / "worker-activation.json")
d.workers.validate(activation,d.workers.policy_keys())
assert len(activation["identities"])==4
assert all(row["phase"]=="after-capture" for row in activation["runtime"].values())
live_ipc=load(OUT / "ipc-live-sockets.json")
assert live_ipc["all_observed_paths_fit"] and all(s["bytes"]<=107 for s in live_ipc["sockets"])
recovery=load(OUT / "recovery.json")
state=load(OUT / "state.json")
assert recovery["j40_health_http"]==200 and state["j40_restored"] and not state["restoration_armed"]
cleanup=recovery["ipc_cleanup"]
assert cleanup["removed_attempt_owned_directory"] and not Path(cleanup["path"]).exists()
current=d.verify_deployment()
assert current["phase_a"]["identities"]==recovery["verification"]["phase_a"]["identities"]
assert not d.foreign_gpu_processes()
for unit in ("j46-profile","j46-recover"):
    assert d.run(["systemctl","--user","show",unit,"-p","MainPID","--value"]).stdout.strip()=="0"
d.run(["sha256sum","-c",str(KP / "release/MANIFEST.sha256")])
d.run(["sha256sum","-c","/opt/deepseek-v41/kernels/prod-j36-register/MANIFEST.sha256"])
d.run(["sha256sum","-c",str(ROOT / "J46-INSTRUMENTATION.sha256")])
for row in load(KP / "j45-20261117/sealed-j40/baseline.json")["sources"]:
    assert d.sha(row["source"])==row["sha256"]
for row in load(HERE / "runtime-source-manifest.json"):
    assert d.sha(row["copy"])==row["sha256"]
wrapper=load(ROOT / "wrapper-validation.json")
assert wrapper["passed"] and wrapper["tests"]==13 and not wrapper["torch_imported"]
for path,digest in wrapper["source_sha256"].items(): assert d.sha(path)==digest
base=load(ROOT / "instrumentation-validation.json")
ipc_tests=load(ROOT / "ipc-validation.json")
assert base["passed"] and base["tests"]==33 and ipc_tests["passed"] and ipc_tests["tests"]==12
main=int(d.run(["systemctl","--user","show","dsv4-c2","-p","MainPID","--value"]).stdout.strip())
locks=json.loads(d.run(["lslocks","--json","--output","PID,PATH"]).stdout)["locks"]
assert any(row.get("pid")==main and row.get("path")=="/tmp/dsv4-v620-performance.lock" for row in locks)
kfd=[]
for pid in Path("/sys/class/kfd/kfd/proc").iterdir():
    group=(Path("/proc")/pid.name/"cgroup").read_text()
    assert "dsv4-c2.service" in group
    kfd.append(dict(pid=int(pid.name),cgroup=group.strip()))
(OUT / "final-unit-state.txt").write_text(d.run(["systemctl","--user","show","j46-profile","j46-recover","dsv4-c2",
    "-p","Id","-p","ActiveState","-p","SubState","-p","MainPID","-p","Result"]).stdout)
(OUT / "unit-journal.txt").write_text(d.run(["journalctl","--user","-u","j46-profile","-u","j46-recover",
    "--since","2026-11-17 19:28:08 UTC","--no-pager"]).stdout)
telemetry=dict(samples=0,partial_lines=0,gpus={},scope="Startup/capture only; no8K/32K/131K inference request or J46 stage profiling")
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
cause="Prepared client calls POST/reset_prefix_cache before8K warmup; endpoint returned404 because dev cache routers are not enabled in the preserved production-equivalent configuration."
result=dict(status="FAILED_WITH_J40_RESTORED",attempt="wrapper-repair-03",total_authorised_startups=3,
    wrapper_repair="CONFIRMED by13 CPU regressions and successful GPU PIECEWISE capture6/6/all4 after-capture runtime proofs",
    cpu_tests=dict(original=33,ipc=12,wrapper=13,total=58),canonical_guard_unchanged=True,
    pieces_captured=6,pieces_requested=6,PIECEWISE_capture_succeeded=True,
    diagnostic_server_started=True,diagnostic_worker_pids=list(activation["identities"]),
    native_worker_selfchecks={pid:dict(checked=row["checked"],mismatches=row["mismatches"]) for pid,row in activation["workers"].items()},
    ipc_repair="CONFIRMED",live_ipc_sockets=live_ipc,private_tmp_cleanup=cleanup,
    failure=failure,root_cause=cause,
    source_references=["worktree/j46/request_case.py:request before any /v1/completions call",
        "runtime/vllm/entrypoints/launchers/api_server/routers.py:34-37",
        "runtime/vllm/entrypoints/serve/__init__.py:43-51"],
    failure_class="WORKLOAD_HARNESS_PRECONDITION_FAILURE_NOT_NUMERICAL_REGRESSION",
    warmup_inference_completed=False,reference_profile_pairs_completed=0,
    attention_stage_observations=0,csr_observations=0,numerical_comparison="NOT RUN",
    attention_ms=None,CSR_ms=None,KV_materialisation_ms=None,sparse_kernel_ms=None,
    end_to_end_prefill_ms=None,coverage=None,duplication=None,avoidable_traffic=None,
    realistic_end_to_end_gain_ceiling_pct=None,J47_decision="UNRESOLVED: no valid measured performance basis",
    recovery="AUTOMATIC_VERIFIED",recovery_verified_utc=verified,production_main_pid=main,
    telemetry=telemetry,further_attempts=0,
    task_not_completed="Startup/capture success is not successful profiling; original measurement objective remains unmet")
save(ROOT / "execution-result.json",result)
for name in ("attention-stage-timing.json","csr-coverage.json"):
    value=load(ROOT / name)
    value.update(status="UNRESOLVED_CACHE_RESET_404_BEFORE_WARMUP",measured=False,observations=[],
        attempt="wrapper-repair-03",PIECEWISE_capture_succeeded=True,reason=cause,failure_evidence="execution-result.json")
    save(ROOT / name,value)
base.update(status="CPU_AND_CAPTURE_PASSED_PROFILING_FAILED_CACHE_API",wrapper_regressions=13,ipc_regressions=12,
    total_cpu_tests=58,PIECEWISE_capture_succeeded=True,worker_activation_passed=True,
    runtime_started_successfully=True,runtime_import_gpu_tested=True,gpu_measurements_completed=False,
    diagnostic_admitted_measurement_paths_tested=False,recovery_live_gpu_tested=True,
    numerical_reference_comparison="NOT RUN",execution_evidence="execution-result.json",
    validation_gap="Workload harness assumed optional dev cache API availability; missing endpoint was not preflighted before maintenance")
save(ROOT / "instrumentation-validation.json",base)
rollback=d.verify_rollback_readiness()
assert rollback["passed"]
save(ROOT / "production-health.json",dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
    production="J40_RESTORED_UNCHANGED",health_http=200,service=d.service_state(),main_pid=main,
    verification=current,gpu_lock_owner=main,kfd_clients=kfd,no_J46_gpu_processes=True,
    original_j40_asset_hashes_verified=42,j36_sealed_manifest_verified=True,
    canonical_guard_source_unchanged=True,private_tmp_removed=True,rollback_readiness=rollback,
    driver_memory_now=driver_vram.snapshot()))
run_state=load(ROOT / "attempt03-run-state.json")
run_state.update(status="FAILED_WITH_J40_RESTORED",final_main_pid=0,PIECEWISE_capture_succeeded=True,
    failure=cause,recovery_verified_utc=verified,next="STOP: no further attempt or runtime/client changes authorised in this assignment")
save(ROOT / "attempt03-run-state.json",run_state)
setup=load(ROOT / "attempt03-setup.json")
setup.update(status="EXECUTED_CAPTURE_PASSED_WORKLOAD_API_FAILED",private_tmp_removed=True)
save(ROOT / "attempt03-setup.json",setup)
checkpoint=load(ROOT / "checkpoint.json")
checkpoint.update(phase="FAILED WITH J40 RESTORED: CAPTURE FIX VERIFIED; CACHE RESET404",gpu_jobs_started=3,
    cpu_tests=58,PIECEWISE_capture_succeeded=True,profiling_observations=0,next="Stop; see execution-result.json and updated report")
save(ROOT / "checkpoint.json",checkpoint)
report=f'''# J46 wrapper repair — FAILED WITH J40 RESTORED

## Final outcome

**The wrapper repair succeeded, including actual PIECEWISE capture6/6 and four-worker startup. The profiling experiment failed before the8K inference request.** No valid attention timings, CSR coverage, matched prefill or numerical reference/profile observations were collected. Startup is not presented as completion of the measurement objective.

## Diagnostic repair — CONFIRMED

J40's StageJ installer unwraps exactly one public `__wrapped__` link. The old diagnostic wrapper hid that contract. The diagnostic-only `method_wrapper` now preserves signature/name/doc/annotations/attributes with `functools.wraps`, and for `_o_proj` exposes the original callable's existing one-link target. Normal eager calls still invoke the guarded callable, never the unwrapped target. The existing graph installer alone creates its usual graph-safe scope.

Adding `wraps` alone would leave an extra link and was explicitly tested as a failing counterexample. Thirteen CPU regressions execute the actual canonical/StageJ installer functions via AST: metadata, original signature, eager guard rejection during incorrect capture/compile, three installation orders, exact argument/output identity, single projection execution and scope cleanup. The original33 tests and12 IPC regressions also pass: **58 CPU tests total**. No numerical kernel, policy, model, quantisation, index ordering, HC-head behaviour or canonical guard source was changed.

Hardware evidence in `worktree/j46/attempt/server.log`: PIECEWISE progress reaches **100%,6/6**, application startup completes, `/health` succeeds. `worker-activation.json` contains four current native J40 worker identities and after-capture records. The previous canonical eager-scope exception does not recur. The optional `_o_proj` sub-timer may be removed by the existing StageJ unwrap; the original projection and outer attention scope are not skipped.

## Exact remaining failure — CONFIRMED

The prepared client successfully tokenized its8K input, then called `POST /reset_prefix_cache` before sending `/v1/completions`. That endpoint returned **HTTP404**. The client raised, the bounded controller stopped J46, and the independent recovery unit restored J40 automatically.

This is a **prepared-workload compatibility defect**, not a numerical-kernel regression: the client assumed an optional development API. The runtime attaches cache-reset routes only through `register_vllm_dev_api_routers`, gated by `VLLM_SERVER_DEV_MODE` (`entrypoints/launchers/api_server/routers.py:34-37`, `serve/__init__.py:43-51`). The preserved production-equivalent environment does not enable that mode.

The cold-cache check was not removed, development endpoints were not enabled, and no additional attempt was launched. Silently proceeding with cached reference inputs would invalidate the planned profiling comparison.

## Requested measurements

| Metric | Result |
|---|---|
| PIECEWISE capture | **PASS,6/6; all four after-capture workers verified** |
| Inclusive attention / CSR / KV materialisation / sparse-kernel timings | **UNRESOLVED — no admitted workload executed** |
|32K/131K end-to-end prefill or stage attribution | **NOT RUN** |
| Complete consumed-prefix CSR coverage / aliases / duplication | **NOT COLLECTED** |
| Numerical reference/profile comparison | **NOT RUN** |
| Avoidable traffic / realistic end-to-end gain ceiling | **UNRESOLVED** |
|>=3% optimisation plausibility / J47 justification | **No measured basis; neither established nor disproved** |

There are **{telemetry['samples']}** passive startup/capture telemetry samples. Their memory/utilisation figures do not measure representative prefill peaks, attention cost or DRAM bandwidth. No historical J36 percentages are substituted for missing J40 measurements, and no logical row reduction is treated as proportional memory-traffic saving. Missing measurements are null, not zero cost.

## Production protection and recovery — CONFIRMED

- Independent J40 restoration verified at **{verified}**.
- Current LAN **HTTP200**, **four workers**, model **dsv4-flash**, context **204800**.
- J40 main PID/GPU-lock owner **{main}**; workers **{', '.join(current['phase_a']['identities'])}**.
- Original J40 release/launcher/drop-ins/kernel/policy,42 preserved asset hashes, cloned numerical runtime and sealed J36 manifest reverified. Canonical guard/StageJ source hashes still match the tested reference.
- Only attempt-owned `/tmp/j46r-gk977bw5` was removed. No J46 GPU process remains. Production configuration was not modified.

## Evidence and stop condition

Attempt01 and02 remain under `attempt-01-records/` and `attempt-02-records/`; current03 raw logs, activation, live socket validation, state/failure and recovery are under `worktree/j46/attempt/`. Earlier full source/coverage methodology is preserved in `pre-execution/J46-REPORT.md`. Prior root metadata is preserved in `attempt-03-before-final/`.

Updated machine-readable files: `execution-result.json`, `attention-stage-timing.json`, `csr-coverage.json`, `instrumentation-validation.json`, `production-health.json`; verified hashes: `J46-EVIDENCE.sha256`.

**FAILED WITH J40 RESTORED.** The original profiling objective remains unmet. A future profiling harness must establish a supported, validated cold-cache control and preflight its availability before a maintenance outage. No such workload/runtime change, further attempt, J47 implementation or promotion is performed here.
'''
(ROOT / "J46-REPORT.md").write_text(report)
files=[p for p in ROOT.rglob("*") if p.is_file() and "__pycache__" not in p.parts and ".git" not in p.parts
       and not (p.is_relative_to(HERE / "runtime") or p.is_relative_to(HERE / "runtime-state"))
       and (p.is_relative_to(HERE) or not p.is_relative_to(ROOT / "worktree")) and p != ROOT / "J46-EVIDENCE.sha256"]
(ROOT / "J46-EVIDENCE.sha256").write_text("".join(f"{d.sha(p)}  {p}\n" for p in sorted(set(files))))
d.run(["sha256sum","-c",str(ROOT / "J46-EVIDENCE.sha256")])
print(json.dumps(dict(status=result["status"],PIECEWISE_capture_succeeded=True,graphs=6,
    diagnostic_workers=4,cpu_tests=58,profiling_observations=0,failure="POST/reset_prefix_cache404",
    j40_health=200,workers=4,private_tmp_removed=True,evidence_files=len(set(files))),indent=2))
