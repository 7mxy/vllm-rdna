"""Reporting/owned-artifact cleanup only. Never start a model or change limits."""
import datetime
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import time

ROOT=Path(__file__).resolve().parent
HERE=ROOT/"worktree/j46"
OUT=HERE/"attempt"
CELL=OUT/"cells/prefill32k-reference"
KP=ROOT.parent
sys.path.insert(0,str(KP/"release"))
sys.path.insert(0,str(KP))
import deploy_k160 as d
import driver_vram


def load(path): return json.loads(path.read_text())
def save(path,value): path.write_text(json.dumps(value,indent=2)+"\n")


archive=ROOT/"attempt-04-before-final"
archive.mkdir(exist_ok=True)
for name in ("J46-REPORT.md","J46-EVIDENCE.sha256","execution-result.json","attention-stage-timing.json",
             "csr-coverage.json","instrumentation-validation.json","production-health.json","attempt04-run-state.json",
             "attempt04-setup.json","checkpoint.json"):
    if not (archive/name).exists(): shutil.copyfile(ROOT/name,archive/name)
server=(CELL/"server.log").read_text()
assert "OSError: [Errno 27] File too large" in server and "os.ftruncate(fd, size)" in server
assert "6/6" in server and "Application startup complete." in server
assert not (OUT/"requests.json").exists() and not (CELL/"warmup.json").exists()
assert len(list((OUT/"cells").iterdir()))==1
assert not list(OUT.rglob("*-csr.bin"))
assert not [p for p in OUT.rglob("prefill*-step*-pid*.json") if "-csr" not in p.name]
activation=load(CELL/"worker-activation.json")
d.workers.validate(activation,d.workers.policy_keys())
assert len(activation["identities"])==4 and all(v["phase"]=="after-capture" for v in activation["runtime"].values())
recovery=load(OUT/"recovery.json")
state=load(OUT/"state.json")
assert recovery["j40_health_http"]==200 and state["j40_restored"] and not state["restoration_armed"]
assert recovery["ipc_cleanup"]["removed_attempt_owned_directory"]
assert not Path(recovery["ipc_cleanup"]["path"]).exists()
current=d.verify_deployment()
assert current["phase_a"]["identities"]==recovery["verification"]["phase_a"]["identities"]
assert not d.foreign_gpu_processes()
d.run(["sha256sum","-c",str(KP/"release/MANIFEST.sha256")])
d.run(["sha256sum","-c","/opt/deepseek-v41/kernels/prod-j36-register/MANIFEST.sha256"])
d.run(["sha256sum","-c",str(ROOT/"J46-INSTRUMENTATION.sha256")])
setup=load(ROOT/"attempt04-setup.json")
for path,digest in setup["attention_sha256"].items(): assert d.sha(path)==digest
for row in load(HERE/"runtime-source-manifest.json"): assert d.sha(row["copy"])==row["sha256"]
for row in load(KP/"j45-20261117/sealed-j40/baseline.json")["sources"]: assert d.sha(row["source"])==row["sha256"]
tests={name:load(ROOT/filename) for name,filename in (("diagnostics","instrumentation-validation.json"),
    ("ipc","ipc-validation.json"),("wrapper","wrapper-validation.json"),("harness","harness-validation.json"))}
assert all(row["passed"] for row in tests.values()) and sum(row["tests"] for row in tests.values())==86
for row in tests.values():
    for path,digest in row["source_sha256"].items(): assert d.sha(path)==digest
env=load(CELL/"runtime-command.json")["env"]
world=next(iter(activation["runtime"].values()))["configuration"]["tp"]
slot=int(env.get("KP_A2A_SLOT_BYTES",str(48<<20)))
required=4096+2*world*slot
limit=int(d.run(["systemctl","--user","show","j46-profile","-p","LimitFSIZE","--value"]).stdout.strip())
prod_limit=int(d.run(["systemctl","--user","show","dsv4-c2","-p","LimitFSIZE","--value"]).stdout.strip())
assert world==4 and required==402657280 and limit==268435456 and prod_limit==536870912 and limit<required<=prod_limit
main=int(d.run(["systemctl","--user","show","dsv4-c2","-p","MainPID","--value"]).stdout.strip())
locks=json.loads(d.run(["lslocks","--json","--output","PID,PATH"]).stdout)["locks"]
assert any(row.get("pid")==main and row.get("path")=="/tmp/dsv4-v620-performance.lock" for row in locks)
kfd=[]
for pid in Path("/sys/class/kfd/kfd/proc").iterdir():
    group=(Path("/proc")/pid.name/"cgroup").read_text()
    assert "dsv4-c2.service" in group
    live_env=(Path("/proc")/pid.name/"environ").read_bytes().split(b"\0")
    assert ("KP_A2A_KEY="+env["KP_A2A_KEY"]).encode() not in live_env
    kfd.append(dict(pid=int(pid.name),cgroup=group.strip()))
assert d.run(["systemctl","--user","show","j46-profile","-p","MainPID","--value"]).stdout.strip()=="0"
assert d.run(["systemctl","--user","show","j46-recover","-p","MainPID","--value"]).stdout.strip()=="0"
# ftruncate failed after O_CREAT|O_TRUNC, leaving an empty attempt-only file.
# Never unlink a live production segment, a symlink, or a nonempty unknown file.
key=env["KP_A2A_KEY"]
assert key=="j46-fresh-04-prefill32k-reference"
shared=Path("/dev/shm")/("kp-a2a-"+key)
shared_cleanup=dict(path=str(shared),already_absent=not shared.exists())
if shared.exists():
    info=shared.lstat()
    assert stat.S_ISREG(info.st_mode) and info.st_uid==os.getuid() and info.st_size==0
    shared_cleanup.update(uid=info.st_uid,mode=oct(stat.S_IMODE(info.st_mode)),bytes=info.st_size,
                          sha256=d.sha(shared),removed_attempt_owned_empty_file=True)
    shared.unlink()
save(OUT/"empty-shm-cleanup.json",shared_cleanup)
(OUT/"final-unit-state.txt").write_text(d.run(["systemctl","--user","show","j46-profile","j46-recover","dsv4-c2",
    "-p","Id","-p","ActiveState","-p","SubState","-p","MainPID","-p","Result","-p","LimitFSIZE"]).stdout)
(OUT/"unit-journal.txt").write_text(d.run(["journalctl","--user","-u","j46-profile","-u","j46-recover",
    "--since","2026-11-17 22:34:32 UTC","--no-pager"]).stdout)
verified=datetime.datetime.fromtimestamp(recovery["verified_utc"],datetime.timezone.utc).isoformat()
rollback=d.verify_rollback_readiness();assert rollback["passed"]
telemetry=load(OUT/"driver-utilisation-summary.json")
cause="Diagnostic LimitFSIZE256MiB was inherited by TP workers and blocked lazy ShardQ all-to-all shared-file ftruncate384MiB+4096 during first8K warmup."
result=dict(status="FAILED_WITH_J40_RESTORED",attempt="fresh-process-04",total_windows=4,
    planned_fresh_process_cells=4,started_cells=1,completed_cells=0,root_cause=cause,
    source="prod-j35/kp_a2a_comm.py:14,35-39",shared_slot_bytes=slot,world_size=world,
    required_shared_file_bytes=required,diagnostic_file_limit_bytes=limit,unchanged_production_file_limit_bytes=prod_limit,
    failure=load(OUT/"failure.json"),cell_failure=load(CELL/"failure.json"),
    endpoint_status="Public APIs/tokenization/completion accepted; completion stream reported EngineCore InternalServerError500, not a successful response",
    cache_semantics="Source-verified first-block salt + parent-hash chain; fresh-process initial counters zero. No completed cold request, so runtime cold-prefix proof is UNRESOLVED.",
    initial_public_metrics=load(CELL/"api-preflight.json")["metrics"],
    warmup_completed=False,reference_profile_pairs_completed=0,PIECEWISE_capture_succeeded=True,
    diagnostic_workers=list(activation["identities"]),cpu_tests={name:row["tests"] for name,row in tests.items()},
    total_cpu_tests=86,attention_stage_observations=0,csr_observations=0,numerical_comparison="NOT RUN",
    attention_ms=None,CSR_ms=None,KV_materialisation_ms=None,sparse_kernel_ms=None,end_to_end_prefill_ms=None,
    coverage=None,duplication=None,avoidable_traffic=None,gain_ceiling_pct=None,J47_decision="UNRESOLVED: no new measured performance basis",
    attention_instrumentation_and_numerical_assets_unchanged=True,development_endpoints_enabled=False,
    recovery="AUTOMATIC_VERIFIED",recovery_verified_utc=verified,production_main_pid=main,
    owned_GPU_cleanup=load(CELL/"process-cleanup.json"),private_tmp_cleanup=recovery["ipc_cleanup"],
    owned_empty_shared_file_cleanup=shared_cleanup,passive_telemetry=telemetry,further_attempts=0)
save(ROOT/"execution-result.json",result)
for name in ("attention-stage-timing.json","csr-coverage.json"):
    value=load(ROOT/name)
    value.update(status="UNRESOLVED_FIRST_WARMUP_SHARED_MEMORY_FILE_LIMIT",measured=False,observations=[],
        attempt="fresh-process-04",reason=cause,failure_evidence="execution-result.json",cold_prefix_measurement_verified=False)
    save(ROOT/name,value)
base=tests["diagnostics"]
base.update(status="CPU_AND_CAPTURE_PASSED_FIRST_WARMUP_FAILED_RESOURCE_POLICY",total_cpu_tests=86,
    ipc_regressions=12,wrapper_regressions=13,full_harness_regressions=28,PIECEWISE_capture_succeeded=True,
    gpu_startup_attempted=True,gpu_tests_run=True,gpu_test_outcome="FAILED_DURING_WARMUP_SHARED_FILE_ALLOCATION",
    gpu_measurements_completed=False,numerical_reference_comparison="NOT RUN",recovery_live_gpu_tested=True,
    attention_instrumentation_unchanged=True,source_cache_namespace_semantics_verified=True,
    runtime_cold_prefix_measurement_verified=False,
    validation_gap="Inherited RLIMIT_FSIZE was not checked against legitimate lazy A2A shared-memory file size; the blanket256MiB log-safety limit also caps ftruncate on /dev/shm",
    execution_evidence="execution-result.json")
save(ROOT/"instrumentation-validation.json",base)
save(ROOT/"production-health.json",dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
    production="J40_RESTORED_UNCHANGED",health_http=200,service=d.service_state(),main_pid=main,
    verification=current,gpu_lock_owner=main,kfd_clients=kfd,no_J46_gpu_processes=True,
    original_j40_asset_hashes_verified=42,j36_sealed_manifest_verified=True,rollback_readiness=rollback,
    original_production_LimitFSIZE_bytes=prod_limit,private_tmp_removed=True,
    driver_memory_now=driver_vram.snapshot()))
for filename in ("attempt04-run-state.json","attempt04-setup.json"):
    value=load(ROOT/filename)
    value.update(status="FAILED_WITH_J40_RESTORED",root_cause=cause,profiling_observations=0,
        recovery_verified_utc=verified,next="STOP: one authorised execution consumed; no automatic retry/resource-policy changes")
    save(ROOT/filename,value)
checkpoint=load(ROOT/"checkpoint.json")
checkpoint.update(phase="FAILED WITH J40 RESTORED: LAZY A2A FILE ALLOCATION EXCEEDS DIAGNOSTIC LIMIT",gpu_jobs_started=4,
    cpu_tests=86,profiling_observations=0,next="Stopped safely with precise blocker; see execution-result.json")
save(ROOT/"checkpoint.json",checkpoint)
report=f'''# J46 fresh-process execution — FAILED WITH J40 RESTORED

## Resume and execution

The interrupted work was resumed from `ARCHIVED_NOT_CONFIGURED`; no controller was active and J40 was healthy/idle. Earlier repairs and all prior attempts were reused/preserved. The completed CPU preflight passed **86 tests** (33 diagnostic,12 IPC,13 wrapper,28 full harness/source-cache/lifecycle).

One bounded execution was launched. Its first fresh TP4 runtime completed PIECEWISE capture, passed four-worker activation/public API checks and began the8K warmup. It failed before that request completed. The other three cells and32K/131K reference/profile measurements were **not run**. No extra attempt, J47 implementation or numerical change was made.

## Exact blocker — CONFIRMED

The diagnostic supervisor sets an inherited **LimitFSIZE={limit} bytes (256MiB)**. ShardQ's lazy communicator creates:

`size = 4096 + 2 * world_size * slot_bytes`

With TP4 and the unchanged48MiB slot default, this is **{required} bytes (384MiB+4096)**. `prod-j35/kp_a2a_comm.py:35-39` creates the file and calls `os.ftruncate`; the first warmup raised **OSError:[Errno27] File too large**. The streamer then reported EngineCore InternalServerError500. An HTTP200 SSE header did not mean inference succeeded.

The blanket file cap was a diagnostic log-safety setting, but also applied to legitimate `/dev/shm` allocation. Production's unchanged **{prod_limit}-byte (512MiB)** limit permits that allocation. This is a resource-policy/harness defect, not evidence of GPU OOM, changed arithmetic or a kernel regression. CPU preflight missed this lazy resource requirement.

The exact worker traceback and warmup SSE failure are preserved in `worktree/j46/attempt/cells/prefill32k-reference/server.log`, root/cell `failure.json`, and `execution-result.json`. The known attempt-owned zero-byte shared file was recorded and removed only after confirming all diagnostic GPU owners were gone and its key was not used by live J40.

## Cache isolation and HTTP audit

- Effective frozen runtime **vLLM0.31.0+rdna**. The only HTTP cache-reset route is development-only; it is not enabled or called.
- Public routes/methods/request fields/model/auth assumptions and cache metrics were checked against the live OpenAPI schema before stopping J40. All actual APIs reached in this run were supported.
- Four **sequential** fresh TP4 cells were planned, one per reference/profile measurement. Each gets the same8K warmup, separate warmup/measurement salts and the same measured salt/input within a pair. No second model overlaps an existing one.
- Actual installed hash functions were CPU-executed: salt enters the first-block extra keys, and subsequent hashes include their parent, isolating every block. Completion renderer/input processor/Request propagation and metric implementation were inspected and source-hashed in `cache-semantics.json`.
- Each completed request must advance the public prefix-query counter with zero hit/external-hit/preemption deltas; salt presence alone is not accepted. Initial first-cell counters were zero, but warmup aborted, so **no completed runtime cold-prefix proof is claimed**.
- Fresh-worker identities, activation, output paths, SSE parsing, strict ordered FP32/logprob comparison, timeout, process cleanup and failure-short-circuit paths were CPU-tested. Working attention instrumentation remained byte-identical.

## Actual measurements and J47 decision

| Requested result | Outcome |
|---|---|
| PIECEWISE capture/four-worker startup | PASS |
| First8K warmup | FAILED before completion |
|32K/131K reference/profile measurements | NOT RUN |
| Attention/CSR/KV materialisation/sparse-kernel timings | UNRESOLVED — no admitted profiling step |
| CSR coverage, aliases, duplication/reuse | NOT COLLECTED |
| Numerical reference/profile comparison | NOT RUN |
| Avoidable KV traffic / realistic end-to-end ceiling | UNRESOLVED |
|>=3% improvement / J47 justification | Not established; no measured performance basis |

Passive memory/utilisation telemetry covers startup/capture and a partial warmup only. It is not a representative prefill peak, stage attribution, cache proof or bandwidth measurement. No historical J36 percentage or logical-row estimate is used as a measured J40 speedup.

## Automatic recovery — CONFIRMED

Independent recovery verified at **{verified}**. J40 has **HTTP200**, **four workers**, model **dsv4-flash**, context **204800**. Main PID/GPU-lock owner **{main}**; workers **{', '.join(current['phase_a']['identities'])}**.

The original J40 release/launcher/drop-ins/kernel/policy,42 preserved source hashes, all3287 cloned numerical runtime files and sealed J36 manifest were reverified. No J46 GPU process remains. The private IPC root was removed by ownership-checked recovery. Production configuration/limits were not changed.

## Evidence and stop condition

Current data: `worktree/j46/attempt/`; previous attempts: `attempt-01-records/`, `attempt-02-records/`, `attempt-03-records/`; earlier source/methodology: `pre-execution/J46-REPORT.md`. Prior root metadata is retained in `attempt-04-before-final/`.

Updated report/evidence: `execution-result.json`, `attention-stage-timing.json`, `csr-coverage.json`, `instrumentation-validation.json`, `production-health.json`, and verified `J46-EVIDENCE.sha256`.

**FAILED WITH J40 RESTORED.** The precise prerequisite for any separately authorised continuation is a resource policy that bounds logs without preventing the required shared-memory file, with a CPU allocation-limit check before outage. No resource limit was raised and no further GPU attempt was made in this assignment.
'''
(ROOT/"J46-REPORT.md").write_text(report)
files=[p for p in ROOT.rglob("*") if p.is_file() and "__pycache__" not in p.parts and ".git" not in p.parts
       and not(p.is_relative_to(HERE/"runtime") or p.is_relative_to(HERE/"runtime-state"))
       and (p.is_relative_to(HERE) or not p.is_relative_to(ROOT/"worktree")) and p!=ROOT/"J46-EVIDENCE.sha256"]
(ROOT/"J46-EVIDENCE.sha256").write_text("".join(f"{d.sha(p)}  {p}\n" for p in sorted(set(files))))
d.run(["sha256sum","-c",str(ROOT/"J46-EVIDENCE.sha256")])
print(json.dumps(dict(status=result["status"],required_shared_file_bytes=required,diagnostic_limit_bytes=limit,
    production_limit_bytes=prod_limit,cpu_tests=86,profiling_observations=0,J40_health=200,workers=4,
    owned_shared_file_cleanup=shared_cleanup,evidence_files=len(set(files))),indent=2))
