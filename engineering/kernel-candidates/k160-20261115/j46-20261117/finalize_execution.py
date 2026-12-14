"""Preserve the single failed startup and verify recovered J40. No GPU jobs."""
import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parent
HERE = ROOT / "worktree/j46"
OUT = HERE / "attempt"
KP = ROOT.parent
sys.path.insert(0,str(KP / "release"))
sys.path.insert(0,str(KP))
import deploy_k160 as d
import driver_vram


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value,indent=2)+"\n")


archive = ROOT / "pre-execution"
archive.mkdir(exist_ok=True)
for name in ("J46-REPORT.md","attention-stage-timing.json","csr-coverage.json",
             "instrumentation-validation.json","production-health.json","checkpoint.json","J46-EVIDENCE.sha256"):
    dest = archive / name
    if not dest.exists():
        shutil.copyfile(ROOT / name,dest)
server = (OUT / "server.log").read_text()
match = re.search(r'ipc path "([^"]+)" is longer than (\d+) characters',server)
assert match, "Unexpected failure; inspect rather than invent cause"
socket_path, limit = match.group(1), int(match.group(2))
assert not (OUT / "requests.json").exists()
observations = list((OUT / "evidence").glob("prefill*-step*-pid*.json"))
assert not observations, "Unexpected partial measurement; inspect it before finalising"
recovery = load(OUT / "recovery.json")
state = load(OUT / "state.json")
assert recovery["j40_health_http"] == 200 and state["j40_restored"] and not state["restoration_armed"]
current = d.verify_deployment()
assert current["phase_a"]["identities"] == recovery["verification"]["phase_a"]["identities"]
assert not d.foreign_gpu_processes()
baseline = load(KP / "j45-20261117/sealed-j40/baseline.json")
for row in baseline["sources"]:
    assert d.sha(row["source"]) == row["sha256"], "Original production asset changed"
d.run(["sha256sum","-c",str(KP / "release/MANIFEST.sha256")])
d.run(["sha256sum","-c","/opt/deepseek-v41/kernels/prod-j36-register/MANIFEST.sha256"])
d.run(["sha256sum","-c",str(ROOT / "J46-INSTRUMENTATION.sha256")])
for row in load(HERE / "runtime-source-manifest.json"):
    assert d.sha(row["copy"]) == row["sha256"], "Prepared numerical runtime changed"
units = d.run(["systemctl","--user","show","j46-profile.service","j46-recover.service","dsv4-c2.service",
    "-p","Id","-p","ActiveState","-p","SubState","-p","MainPID","-p","Result","-p","InvocationID"]).stdout
(OUT / "final-unit-state.txt").write_text(units)
journal = d.run(["journalctl","--user","-u","j46-profile.service","-u","j46-recover.service",
                 "--since","2026-11-17 18:20:00 UTC","--no-pager"]).stdout
(OUT / "unit-journal.txt").write_text(journal)
rollback = d.verify_rollback_readiness()
assert rollback["passed"]
main = int(d.run(["systemctl","--user","show","dsv4-c2","-p","MainPID","--value"]).stdout.strip())
locks = json.loads(d.run(["lslocks","--json","--output","PID,PATH"]).stdout)["locks"]
assert any(row.get("pid") == main and row.get("path") == "/tmp/dsv4-v620-performance.lock" for row in locks)
telemetry = dict(samples=0, invalid_or_partial_lines=0, first_sample_utc=None,last_sample_utc=None,gpus={})
for line in (OUT / "driver-utilisation.jsonl").read_text().splitlines():
    try:
        sample = json.loads(line)
    except ValueError:
        telemetry["invalid_or_partial_lines"] += 1
        continue
    telemetry["samples"] += 1
    telemetry["first_sample_utc"] = telemetry["first_sample_utc"] or sample["utc"]
    telemetry["last_sample_utc"] = sample["utc"]
    for gpu in sample["gpus"]:
        row = telemetry["gpus"].setdefault(gpu["pci"],dict(peak_driver_used_bytes=0, max_gpu_busy_percent=None))
        row["peak_driver_used_bytes"] = max(row["peak_driver_used_bytes"],gpu["driver_used_bytes"])
        busy = gpu.get("gpu_busy_percent")
        if busy is not None:
            row["max_gpu_busy_percent"] = max(row["max_gpu_busy_percent"] or 0,busy)
telemetry["scope"] = "Actual passive observations during failed startup only; not prefill/model memory peaks, kernel utilisation or attention bandwidth"
save(OUT / "startup-telemetry-summary.json",telemetry)
result = dict(status="STARTUP_FAILED_J40_RESTORED", classification="CONFIRMED_INFRASTRUCTURE_FAILURE",
    cause="Prepared TMPDIR plus ZeroMQ UUID exceeds Unix-domain socket path limit",
    socket_path=socket_path, socket_path_utf8_bytes=len(socket_path.encode()),socket_path_limit_bytes=limit,
    server_log="worktree/j46/attempt/server.log:36-98",warmup_completed=False,
    reference_profile_pairs_completed=0,diagnostic_workers_activated=0,hip_event_observations=0,csr_observations=0,
    numerical_comparison="NOT RUN: no inference request reached", profiling_attempts=1,
    primary_intervention="Stopped j46-profile.service after observing child startup traceback; controller was still in its600s HTTP readiness wait. Independent recovery triggered immediately.",
    no_second_attempt=True,instrumentation_or_numerical_code_changed=False,
    recovery="AUTOMATIC VERIFIED",recovery_evidence="worktree/j46/attempt/recovery.json",
    recovery_verified_utc=datetime.datetime.fromtimestamp(recovery["verified_utc"],datetime.timezone.utc).isoformat(),
    telemetry=telemetry,stage_timings=None,coverage=None,materialisation_gain_ceiling=None,
    J47_decision="UNRESOLVED: no measured basis for implementation or >=3% speedup claim",
    prerequisite_for_any_future_attempt="Short isolated IPC temporary path plus CPU socket-path-length preflight; not implemented or retried in this single-attempt assignment")
save(ROOT / "execution-result.json",result)
for name in ("attention-stage-timing.json","csr-coverage.json"):
    value = load(archive / name)
    value.update(status="UNRESOLVED_STARTUP_FAILURE",measured=False,maintenance_authorised=True,
                 failure_evidence="execution-result.json",reason=result["cause"])
    save(ROOT / name,value)
validation = load(archive / "instrumentation-validation.json")
validation.update(status="CPU_TESTS_PASSED_GPU_STARTUP_FAILED",gpu_measurement_authorised=True,
    gpu_startup_attempted=True,gpu_measurements_completed=False,recovery_live_gpu_tested=True,
    runtime_started_successfully=False,units_installed_by_this_task=True,
    execution_evidence="execution-result.json",
    validation_gap="33 CPU tests did not cover ZeroMQ IPC pathname length; passing them did not establish runtime startup")
save(ROOT / "instrumentation-validation.json",validation)
save(ROOT / "production-health.json",dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
    production="J40_RESTORED_UNCHANGED",health_http=200,service=d.service_state(),main_pid=main,
    verification=current,production_restarted=True,recovery="independent j46-recover.service succeeded",
    gpu_lock_owner=main,foreign_gpu_processes=[],original_j40_source_hashes_verified=42,
    j36_sealed_manifest_verified=True,instrumentation_hashes_unchanged=True,
    rollback_readiness=rollback,driver_memory_now=driver_vram.snapshot()))
checkpoint = load(ROOT / "checkpoint.json")
checkpoint.update(phase="STOPPED_AFTER_SINGLE_STARTUP_FAILURE; J40_RESTORED",authorization="Explicit user instruction2026-11-17T18:20:24Z; one attempt consumed",
    gpu_jobs_started=1,profiling_observations=0,next="No automatic retry; see execution-result.json and report")
save(ROOT / "checkpoint.json",checkpoint)
old_report = (archive / "J46-REPORT.md").read_text()
methods = old_report.split("## 2. Source-resolved attention call graph",1)[1].split("## 6. Execution and restoration plan",1)[0]
report = f'''# J46 — executed once; startup failed; J40 restored

## Outcome

**The authorised experiment was launched, not deferred for approval. It failed during diagnostic runtime startup, before the8K warmup or any profiling request.** J40 was automatically restored by the independent recovery unit and has been reverified.

- Exact failure: `zmq.error.ZMQError`: prepared socket path is **{result['socket_path_utf8_bytes']} UTF-8 bytes**, exceeding the **{limit}-byte** Unix-domain IPC limit.
- The long experimental `TMPDIR` plus the UUID caused the failure. Source: `worktree/j46/attempt/server.log:36-98`; the API process reached CUDA device initialisation, but did not start TP workers/model execution.
- The controller remained in its readiness wait after the child exited. On inspection, the primary stopped the profiling unit to expedite recovery instead of leaving production down until the600s wait expired.
- No instrumentation rebuild, numerical change, second profiling campaign or J47 implementation was performed.

## Requested measurements

| Deliverable | Actual result |
|---|---|
| Attention / index / CSR preparation timing | **UNRESOLVED — no execution** |
| KV gather / materialisation timing | **UNRESOLVED — no execution** |
| Sparse kernel / synchronisation timing | **UNRESOLVED — no execution** |
| Stage fraction of prefill time | **UNRESOLVED — no prefill completed** |
| CSR coverage / duplication / adjacent reuse | **UNRESOLVED — no CSR observation** |
| Numerical reference/profile comparison | **NOT RUN — neither request reached** |
| Passive startup memory/utilisation | **Collected**, {telemetry['samples']} samples; see `worktree/j46/attempt/startup-telemetry-summary.json` |
| >=3% end-to-end gain / J47 decision | **UNRESOLVED**, no measured basis for implementation or rejection |

Startup driver telemetry is not a model-prefill peak or attention bandwidth measurement. No historical J36/J40 timing has been substituted for missing measurements, and missing observations are null, not zero cost.

## Production recovery — CONFIRMED

- Independent `j46-recover.service` verified recovery at **{result['recovery_verified_utc']}**.
- LAN health **HTTP200**, four current TP workers, model **dsv4-flash**, context **204800**.
- MainPID/GPU-lock owner **{main}**; workers **{', '.join(current['phase_a']['identities'])}**.
- Original J40 release, launcher/drop-ins/kernel/policy and sealed J36 manifests reverified. All42 preserved J40 source hashes and prepared instrumentation hashes remain unchanged.
- Diagnostic and recovery units are inactive after this one attempt; no experimental model remains serving. Production C2 configuration was not changed.

## Evidence and validation limits

`execution-result.json` records the exact failure/path lengths, unit intervention and recovery. Raw server/driver/unit logs and state are preserved. The previous preparation report/JSON/manifest are archived in `pre-execution/`; `J46-EVIDENCE.sha256` is updated for the executed outcome.

The33 CPU tests passed on the unchanged scripts but did not test IPC socket pathname length. GPU startup failure does not falsify the numerical kernels; no numerical comparison ran. Any future attempt needs a short isolated IPC temporary path and a CPU length guard. That fix and a retry were **not** performed under this single-attempt instruction.

## Unchanged methodology and source analysis (preparation record)

The following source and diagnostic design remain CPU-prepared, **not measured GPU results**. The detailed former readiness record is preserved in `pre-execution/J46-REPORT.md`.

## 2. Source-resolved attention call graph{methods}

## Final disposition

**Stopped after a failed bounded startup with J40 safely restored.** Actual sparse-attention costs, materialisation ceiling and J47 viability remain UNRESOLVED. No speedup or successful profiling claim is made.
'''
(ROOT / "J46-REPORT.md").write_text(report)
archive_files = sorted(p for p in archive.rglob("*") if p.is_file())
files = [ROOT / name for name in ("J46-REPORT.md","attention-stage-timing.json","csr-coverage.json",
    "instrumentation-validation.json","production-health.json","checkpoint.json","execution-result.json",
    "MAINTENANCE-AUTHORISED.json","J46-INSTRUMENTATION.sha256","qwen-review.json",
    "j46-profile.service","j46-recover.service","finalize_execution.py","window.log","recovery.log")]
files += sorted(p for p in OUT.rglob("*") if p.is_file()) + archive_files
files += [Path(line.split(None,1)[1].strip()) for line in (ROOT / "J46-INSTRUMENTATION.sha256").read_text().splitlines()]
files = sorted(set(files))
(ROOT / "J46-EVIDENCE.sha256").write_text("".join(f"{d.sha(path)}  {path}\n" for path in files))
d.run(["sha256sum","-c",str(ROOT / "J46-EVIDENCE.sha256")])
print(json.dumps(dict(status=result["status"],socket_path_bytes=result["socket_path_utf8_bytes"],limit=limit,
    j40_health=200,workers=4,passive_startup_samples=telemetry["samples"],
    profiling_observations=0,evidence_files=len(files)),indent=2))
