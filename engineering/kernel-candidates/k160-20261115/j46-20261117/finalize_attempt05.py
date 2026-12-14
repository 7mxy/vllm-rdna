"""Seal valid partial measurements and the unchanged diagnostic memory admission abort."""
import datetime
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import time

ROOT=Path(__file__).resolve().parent;HERE=ROOT/"worktree/j46";OUT=HERE/"attempt";KP=ROOT.parent
REF=OUT/"cells/prefill32k-reference";PRO=OUT/"cells/prefill32k-profile"
sys.path.insert(0,str(KP/"release"));sys.path.insert(0,str(HERE));sys.path.insert(0,str(KP))
import deploy_k160 as d
import driver_vram
from request_case import compare

def load(path): return json.loads(path.read_text())
def save(path,value): path.write_text(json.dumps(value,indent=2)+"\n")
def utc(value): return datetime.datetime.fromtimestamp(value,datetime.timezone.utc).isoformat()

archive=ROOT/"attempt-05-before-final";archive.mkdir(exist_ok=True)
for name in ("J46-REPORT.md","J46-EVIDENCE.sha256","execution-result.json","attention-stage-timing.json","csr-coverage.json",
             "instrumentation-validation.json","production-health.json","attempt05-run-state.json","attempt05-setup.json","checkpoint.json"):
    if not (archive/name).exists(): shutil.copyfile(ROOT/name,archive/name)
failure=load(OUT/"failure.json");profile_failure=load(PRO/"failure.json")
server=(PRO/"server.log").read_text()
assert "ValueError: Insufficient diagnostic driver headroom" in server
assert not list(OUT.rglob("*-csr.bin")) and not list(OUT.rglob("prefill*-step*-pid*.json"))
assert not (PRO/"measurement.json").exists()
assert len(list((OUT/"cells").iterdir()))==2
requests=load(OUT/"requests.json");reference=requests["prefill32k"]["reference"]
assert reference["prompt_tokens"]==32768 and reference["cache_proof"]["cold_prefix_verified"]
assert "instrumented" not in requests["prefill32k"]
warm_ref,warm_pro=load(REF/"warmup.json"),load(PRO/"warmup.json")
assert warm_ref["cache_proof"]["cold_prefix_verified"] and warm_pro["cache_proof"]["cold_prefix_verified"]
warm_numerical=compare(warm_ref,warm_pro)
for cell in (REF,PRO):
    activation=load(cell/"worker-activation.json")
    d.workers.validate(activation,d.workers.policy_keys())
    assert all(row["phase"]=="after-capture" for row in activation["runtime"].values())
assert load(REF/"process-cleanup.json")["all_KFD_clients_drained"]
assert load(PRO/"process-cleanup.json")["all_KFD_clients_drained"]
recovery=load(OUT/"recovery.json");state=load(OUT/"state.json")
assert recovery["j40_health_http"]==200 and state["j40_restored"] and not state["restoration_armed"]
assert recovery["ipc_cleanup"]["removed_attempt_owned_directory"] and not Path(recovery["ipc_cleanup"]["path"]).exists()
current=d.verify_deployment();assert current["phase_a"]["identities"]==recovery["verification"]["phase_a"]["identities"]
assert not d.foreign_gpu_processes()
d.run(["sha256sum","-c",str(KP/"release/MANIFEST.sha256")])
d.run(["sha256sum","-c","/opt/deepseek-v41/kernels/prod-j36-register/MANIFEST.sha256"])
d.run(["sha256sum","-c",str(ROOT/"J46-INSTRUMENTATION.sha256")])
for path,digest in load(ROOT/"attempt05-setup.json")["attention_sha256"].items(): assert d.sha(path)==digest
for row in load(HERE/"runtime-source-manifest.json"): assert d.sha(row["copy"])==row["sha256"]
for row in load(KP/"j45-20261117/sealed-j40/baseline.json")["sources"]: assert d.sha(row["source"])==row["sha256"]
resource_proof=load(ROOT/"resource-preflight-before-stop.json")
assert resource_proof["passed"] and resource_proof["preflight_resources_cleaned"]
assert resource_proof["child"]["reserved_bytes"]>=402657280 and resource_proof["parent_fsize"]==[536870912]*2
testfiles={"diagnostics":"instrumentation-validation.json","ipc":"ipc-validation.json","wrapper":"wrapper-validation.json",
           "harness":"harness-validation.json","resources":"resource-validation.json"}
tests={name:load(ROOT/path) for name,path in testfiles.items()}
assert sum(row["tests"] for row in tests.values())==97 and all(row["passed"] for row in tests.values())
for row in tests.values():
    for path,digest in row["source_sha256"].items(): assert d.sha(path)==digest
main=int(d.run(["systemctl","--user","show","dsv4-c2","-p","MainPID","--value"]).stdout.strip())
locks=json.loads(d.run(["lslocks","--json","--output","PID,PATH"]).stdout)["locks"]
assert any(row.get("pid")==main and row.get("path")=="/tmp/dsv4-v620-performance.lock" for row in locks)
kfd=[];live_keys=set()
for pid in Path("/sys/class/kfd/kfd/proc").iterdir():
    proc=Path("/proc")/pid.name;cg=(proc/"cgroup").read_text();assert "dsv4-c2.service" in cg
    kfd.append(dict(pid=int(pid.name),cgroup=cg.strip()))
    for item in (proc/"environ").read_bytes().split(b"\0"):
        if item.startswith(b"KP_A2A_KEY="): live_keys.add(item.split(b"=",1)[1].decode())
for unit in ("j46-profile","j46-recover"):
    assert d.run(["systemctl","--user","show",unit,"-p","MainPID","--value"]).stdout.strip()=="0"
previous_cleanups={row["path"]:row for row in load(OUT/"owned-shared-memory-cleanup.json")} if (OUT/"owned-shared-memory-cleanup.json").exists() else {}
cleanups=[]
for cell in (REF,PRO):
    key=load(cell/"runtime-command.json")["env"]["KP_A2A_KEY"]
    assert key in {"j46-fresh-04-prefill32k-reference","j46-fresh-04-prefill32k-profile"} and key not in live_keys
    path=Path("/dev/shm")/("kp-a2a-"+key)
    record=previous_cleanups.get(str(path),dict(path=str(path),already_absent=not path.exists()))
    if path.exists():
        assert not record.get("removed_attempt_owned_unmapped_segment"), "Previously cleaned path reappeared; inspect instead"
        info=path.lstat()
        assert stat.S_ISREG(info.st_mode) and info.st_uid==os.getuid() and info.st_size in (0,402657280)
        assert info.st_mtime>=state["started"]-5
        record.update(uid=info.st_uid,bytes=info.st_size,inode=info.st_ino,removed_attempt_owned_unmapped_segment=True)
        path.unlink()
    cleanups.append(record)
save(OUT/"owned-shared-memory-cleanup.json",cleanups)
(OUT/"final-unit-state.txt").write_text(d.run(["systemctl","--user","show","j46-profile","j46-recover","dsv4-c2",
    "-p","Id","-p","ActiveState","-p","SubState","-p","MainPID","-p","Result","-p","LimitFSIZE"]).stdout)
(OUT/"unit-journal.txt").write_text(d.run(["journalctl","--user","-u","j46-profile","-u","j46-recover",
    "--since","2026-11-18 06:50:12 UTC","--no-pager"]).stdout)
# Sampled driver-free history is not allocator-reusable memory, nor the exact
# instantaneous value returned by mem_get_info at the failed admission check.
start=(PRO/"warmup.json").stat().st_mtime;end=profile_failure["utc"]
memory=dict(scope="Profile request interval after warmup evidence write until client error;0.5s driver samples",
    begin_utc=utc(start),end_utc=utc(end),samples=0,gpus={},guard_required_runtime_mem_get_info_free_bytes=32*1024**2,
    instantaneous_guard_value=None,allocator_reusable_bytes=None,
    caveat="Guard rejected the runtime mem_get_info predicate, not an observed CUDA OOM. Sysfs VRAM-free samples stayed above32MiB; the exact runtime return/device/instant is unlogged. Timing/transient/device/accounting differences remain unresolved. Neither view alone establishes caching-allocator or graph-private reusable capacity.")
for line in (OUT/"driver-utilisation.jsonl").read_text().splitlines():
    try: sample=json.loads(line)
    except ValueError: continue
    stamp=datetime.datetime.fromisoformat(sample["utc"]).timestamp()
    if not start<=stamp<=end: continue
    memory["samples"]+=1
    for gpu in sample["gpus"]:
        row=memory["gpus"].setdefault(gpu["pci"],dict(minimum_sampled_driver_free_bytes=gpu["driver_free_bytes"],
             maximum_sampled_driver_used_bytes=gpu["driver_used_bytes"],closest_sample_delta_s=abs(stamp-end)))
        row["minimum_sampled_driver_free_bytes"]=min(row["minimum_sampled_driver_free_bytes"],gpu["driver_free_bytes"])
        row["maximum_sampled_driver_used_bytes"]=max(row["maximum_sampled_driver_used_bytes"],gpu["driver_used_bytes"])
        if abs(stamp-end)<=row["closest_sample_delta_s"]:
            row.update(closest_sample_delta_s=abs(stamp-end),closest_to_client_failure_free_bytes=gpu["driver_free_bytes"],closest_sample_utc=sample["utc"])
save(OUT/"profile-driver-headroom.json",memory)
rate=32768/reference["ttft_s"]
partial=dict(prompt_tokens=32768,ttft_s=reference["ttft_s"],total_wall_s=reference["wall_s"],
    effective_prompt_tokens_per_ttft_s=rate,cold_prefix_proof=reference["cache_proof"],
    scope="One uninstrumented reference request;TTFT includes first generation/network/host overhead, not pure GPU prefill and not an optimisation speedup",
    source="worktree/j46/attempt/requests.json:prefill32k.reference")
numerical=dict(warmup_8k_fresh_process_comparison=warm_numerical,
    generated_tokens_compared=len(warm_ref["token_ids"]),comparison="Chosen token IDs/text, FP32 logprob bits and ordered returned top-k bits",
    full_32k_reference_profile_comparison="NOT RUN:profile did not finish",full_131k_comparison="NOT RUN",
    source_reference="cells/prefill32k-reference/warmup.json",source_profile="cells/prefill32k-profile/warmup.json")
save(ROOT/"numerical-results.json",numerical)
save(ROOT/"cache-isolation-results.json",dict(source_namespace_semantics=load(ROOT/"cache-semantics.json"),
    reference_warmup=warm_ref["cache_proof"],profile_warmup=warm_pro["cache_proof"],reference_32k=reference["cache_proof"],
    profile_32k_completed_proof=None,fresh_process_identities={cell.name:load(cell/"worker-activation.json")["identities"] for cell in (REF,PRO)},
    no_development_endpoints=True,measurement_namespace_unchanged_between_pair=True))
cause="Preserved diagnostic admission guard rejected all four workers at first selected profile step: torch.cuda.mem_get_info free bytes below32MiB. No timing events or CSR snapshots were admitted."
verified=utc(recovery["verified_utc"])
result=dict(status="FAILED_WITH_J40_RESTORED",attempt="resource-policy-05",partial_valid_measurements=True,
    total_authorised_windows=5,fresh_models_started_this_window=2,planned_fresh_models=4,
    resource_policy_fix_confirmed=True,actual_context_resource_preflight=resource_proof,
    cpu_tests={name:row["tests"] for name,row in tests.items()},total_cpu_tests=97,
    root_cause=cause,profile_failure=profile_failure,failure=failure,
    reference_32k=partial,warmup_numerical=numerical,profile_driver_headroom=memory,
    warmups_completed=2,profile_request_completed=False,reference_profile_pairs_completed=0,
    context_131k_executed=False,attention_timing_observations=0,csr_observations=0,
    stage_times=None,coverage=None,duplication=None,avoidable_traffic=None,gain_ceiling_pct=None,
    J47_decision="UNRESOLVED: no measured attention/KV critical-path basis; reference throughput alone does not justify optimisation",
    numerical_or_attention_code_changed=False,guard_weakened=False,development_apis_enabled=False,
    recovery="AUTOMATIC_VERIFIED",recovery_verified_utc=verified,production_main_pid=main,
    owned_shared_memory_cleanup=cleanups,private_tmp_cleanup=recovery["ipc_cleanup"],further_attempts=0)
save(ROOT/"execution-result.json",result)
save(ROOT/"attention-stage-timing.json",dict(status="PARTIAL_COLD_REFERENCE_ONLY_DIAGNOSTIC_HEADROOM_GUARD",measured=False,
    stage_timings_measured=False,reference_request_measured=True,reference_32k=partial,warmup_numerical=numerical,
    observations=[],inclusive_attention_ms=None,CSR_preparation_ms=None,KV_materialisation_ms=None,sparse_kernel_ms=None,
    attention_share_of_J40_prefill=None,realistic_gain_ceiling_pct=None,profile_guard=memory,
    missing_measurements_are_not_zero=True,failure_evidence="execution-result.json"))
save(ROOT/"csr-coverage.json",dict(status="UNRESOLVED_ADMISSION_GUARD_BEFORE_SNAPSHOT",measured=False,records=[],
    consumed_CSR_entries=None,unique_logical_rows=None,physical_aliases=None,coverage=None,duplication=None,
    materialized_rows=None,requested_bytes=None,actual_DRAM_bytes=None,complete_consumed_prefix_required=True))
base=tests["diagnostics"]
base.update(status="RESOURCE_FIX_AND_REFERENCE_VALID_PROFILE_ADMISSION_GUARD_BLOCKED",total_cpu_tests=97,
    ipc_regressions=12,wrapper_regressions=13,harness_regressions=28,resource_regressions=11,
    actual_service_resource_preflight_passed=True,real_384mib_allocation_and_cleanup_verified=True,
    PIECEWISE_capture_succeeded=True,completed_cold_reference32k=True,warmup_numeric_exact=True,
    gpu_stage_measurements_completed=False,recovery_live_gpu_tested=True,attention_instrumentation_unchanged=True,
    validation_gap="Startup driver-free headroom does not establish headroom at a later sampling step; existing conservative guard refused admission. Allocator-reusable capacity was not measured.")
save(ROOT/"instrumentation-validation.json",base)
rollback=d.verify_rollback_readiness();assert rollback["passed"]
save(ROOT/"production-health.json",dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
    production="J40_RESTORED_UNCHANGED",health_http=200,service=d.service_state(),main_pid=main,
    verification=current,gpu_lock_owner=main,kfd_clients=kfd,no_J46_gpu_processes=True,
    original_j40_asset_hashes_verified=42,j36_sealed_manifest_verified=True,rollback_readiness=rollback,
    owned_private_tmp_removed=True,owned_shared_memory_cleanups=cleanups,driver_memory_now=driver_vram.snapshot()))
for name in ("attempt05-run-state.json","attempt05-setup.json"):
    value=load(ROOT/name);value.update(status="FAILED_WITH_J40_RESTORED_PARTIAL_REFERENCE_VALID",root_cause=cause,
        recovery_verified_utc=verified,next="STOP: no guard relaxation/configuration changes or further GPU attempt in this assignment")
    save(ROOT/name,value)
checkpoint=load(ROOT/"checkpoint.json")
checkpoint.update(phase="FAILED WITH J40 RESTORED; VALID32KREFERENCE; PROFILEHEADROOMBLOCKED",gpu_jobs_started=5,cpu_tests=97,
    profiling_observations=0,reference_measurements=1,next="Stopped safely; see measured partial data and exact admission blocker")
save(ROOT/"checkpoint.json",checkpoint)
(OUT/"final-unit-state.txt").write_text(d.run(["systemctl","--user","show","j46-profile","j46-recover","dsv4-c2",
    "-p","Id","-p","ActiveState","-p","SubState","-p","MainPID","-p","Result","-p","LimitFSIZE"]).stdout)
(OUT/"unit-journal.txt").write_text(d.run(["journalctl","--user","-u","j46-profile","-u","j46-recover",
    "--since","2026-11-18 06:50:12 UTC","--no-pager"]).stdout)
memtable="\n".join(f"|{pci}|{row['minimum_sampled_driver_free_bytes']}|{row['closest_to_client_failure_free_bytes']}|{row['closest_sample_delta_s']:.3f}|" for pci,row in memory["gpus"].items())
report=f'''# J46 resource-policy window — partial valid reference; J40 restored

## Final status

**FAILED WITH J40 RESTORED.** The resource-policy fix succeeded and this window produced a valid cold32K reference and two numerically equal8K warmups. The32K profile arm was safely rejected before timing admission. No131K runs, completed reference/profile pair, CSR snapshots or attention-stage measurements exist. No further attempt, guard relaxation, kernel change or J47 implementation was made.

## Confirmed resource correction and preparation

- Diagnostic FSIZE now matches unchanged J40: **536870912 bytes**, soft and hard. Log control is separate:16MiB chunks plus one backup,32MiB retained per cell. Neither mechanism caps legitimate shared files at256MiB.
- The preflight ran under the actual `j46-profile.service` PID105765 before J40 stopped. Its child inherited512MiB, successfully truncated and physically reserved **402657280 bytes** on `/dev/shm`, then removed all probe resources. Filesystem capacity, CPU memory, descriptor/memlock soft+hard limits and cgroup task/memory policies were checked.
- **97 CPU tests passed:** original86 plus11 resource/logging regressions, including the real former256MiB EFBIG failure and correct512MiB allocation/cleanup. The entire protected attention package and3287 numerical runtime files stayed byte-identical.
- Two sequential fresh TP4 instances completed PIECEWISE capture and native worker activation. They received the same8K warmup and separate warmup/measurement namespaces. No development API was enabled or used.

## New valid measurements — CONFIRMED, limited scope

|Result|Observed value|
|---|---:|
|32K reference prompt|32768 tokens|
|Reference TTFT|{reference['ttft_s']:.9f}s|
|Reference total request wall time|{reference['wall_s']:.9f}s|
|Prompt tokens / TTFT|{rate:.3f}tok/s|
|Reference prefix hits / external hits / preemptions|0 /0 /0 delta|
|Warmup comparison|Strict exact on {len(warm_ref['token_ids'])} generated IDs, FP32 token-logprob bits and ordered returned top-k bits|

This is a **single reference request**, not a J40/J46 speedup or a pure GPU duration. TTFT includes first-token, host/launch and network overhead. Both8K warmups and the32K reference have completed public-counter cold-prefix proofs; the aborted profile has no completed request proof. See `cache-isolation-results.json`, `numerical-results.json` and raw per-cell JSONs.

## Exact profiling blocker — CONFIRMED

At the first selected profile step40, all four workers raised `ValueError: Insufficient diagnostic driver headroom` from the preserved observer. Its admission condition requires `torch.cuda.mem_get_info()[0] >= 32*1024**2`. The guard rejected before creating timing events or copying CSR data. The runtime then returned an engine-error stream; the supervisor cleaned its owned processes and restored J40 automatically.

The exact instantaneous free-byte values were not logged, so only the failed32MiB predicate is established at admission. This is **not a CUDA OOM or a numerical mismatch**. Driver-free capacity is not caching-allocator unused/reserved or graph-private reusable capacity. The allocator budget and safe incremental diagnostic footprint remain UNRESOLVED; the threshold was not weakened.

**Important discrepancy:** all74 sampled sysfs VRAM-free observations in this profile interval remained above32MiB (minimum about106MiB per GPU), while the runtime `mem_get_info` predicate failed. These are not simultaneous identical observations: the exact runtime value/device and evaluation instant were not captured. A short transient or differences in device/accounting cannot be distinguished from these logs. Do not interpret the guard failure as proof of physical VRAM exhaustion or call the sampled minimum its instantaneous return.

Actual0.5s driver samples after profile warmup through client failure:

|GPU PCI|Minimum sampled free bytes|Free bytes in closest sample|Distance from client failure,s|
|---|---:|---:|---:|
{memtable}

Sample minima are not the unlogged instantaneous `mem_get_info` values. Detailed bounds/timestamps are in `worktree/j46/attempt/profile-driver-headroom.json`. No GPU-memory figure is converted into time attribution or traffic saving.

## Requested stage/coverage results

|Metric|Outcome|
|---|---|
|Attention critical path / CSR preparation / KV gather / sparse kernel time|UNRESOLVED — no admitted timing observation|
|Stage percentage of prefill / realistic avoidable-cost ceiling|UNRESOLVED — reference TTFT alone is insufficient|
|Consumed CSR prefix / unique rows / aliases / duplication / traffic|NOT COLLECTED; missing is not zero|
|32K reference/profile numerical comparison|NOT RUN; profile did not complete|
|131K measurements|NOT RUN after safety abort|
|>=3% optimisation / J47|No new measured critical-path basis; neither demonstrated nor disproved|

No overlapping stage times were added and no J36 percentages or logical-row estimates were substituted for missing J40 observations. Attention profiling remains incomplete despite the valid reference and warmup results.

## Recovery — CONFIRMED

Independent J40 restoration verified at **{verified}**. Current health **HTTP200**, four workers, model **dsv4-flash**, context **204800**. MainPID/GPU-lock owner **{main}**; workers **{', '.join(current['phase_a']['identities'])}**.

Original J40 release/launcher/drop-ins/kernel/policy,42 preserved production asset hashes, cloned numerical runtime and sealed J36 manifest were reverified. No J46 GPU process remains. Ownership-checked recovery removed the private IPC directory. Only the two known, now-unmapped attempt-owned shared segments were removed after checking keys against live J40; production segments were untouched.

## Evidence and stop

`execution-result.json`, `attention-stage-timing.json`, `csr-coverage.json`, `numerical-results.json`, `cache-isolation-results.json`, `production-health.json` and `J46-EVIDENCE.sha256` describe this outcome. Raw current data is under `worktree/j46/attempt/`; prior windows remain under `attempt-01-records/` through `attempt-04-records/`. Earlier preparation methodology and call graph remain in `pre-execution/J46-REPORT.md`.

**Stop with precise blocker, not a successful-profiling claim.** Any future continuation must establish a defensible same-process allocator/driver/graph-private diagnostic-memory budget before deciding whether observation can be safely admitted. No such new GPU experiment or admission-policy change is performed here.
'''
(ROOT/"J46-REPORT.md").write_text(report)
files=[p for p in ROOT.rglob("*") if p.is_file() and "__pycache__" not in p.parts and ".git" not in p.parts
       and not(p.is_relative_to(HERE/"runtime") or p.is_relative_to(HERE/"runtime-state"))
       and (p.is_relative_to(HERE) or not p.is_relative_to(ROOT/"worktree")) and p!=ROOT/"J46-EVIDENCE.sha256"]
(ROOT/"J46-EVIDENCE.sha256").write_text("".join(f"{d.sha(p)}  {p}\n" for p in sorted(set(files))))
d.run(["sha256sum","-c",str(ROOT/"J46-EVIDENCE.sha256")])
print(json.dumps(dict(status=result["status"],reference_32k=partial,warmup_numerical=numerical,
    profile_memory=memory,production_health=200,workers=4,owned_shared_segments_cleaned=len(cleanups),
    evidence_files=len(set(files))),indent=2))
