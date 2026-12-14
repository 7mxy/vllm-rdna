"""Archive harness03, then configure ONE fresh-process cache-isolated experiment."""
import hashlib
import ast
import json
from pathlib import Path
import shutil
import sys
from uuid import uuid4

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
KP=ROOT.parent
sys.path.insert(0,str(KP / "release"))
import deploy_k160 as d
import ipc_safety


def save(path,value): path.write_text(json.dumps(value,indent=2))
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def idle():
    assert d.verify_deployment()["lan_health"] and not d.foreign_gpu_processes()
    d.idle()
    for unit in ("j46-profile","j46-recover"):
        assert d.run(["systemctl","--user","show",unit,"-p","MainPID","--value"]).stdout.strip()=="0"


def archive():
    idle()
    assert not (ROOT / "attempt04-setup.json").exists()
    state=json.loads((HERE / "attempt/state.json").read_text())
    assert state["j40_restored"] and not state["restoration_armed"]
    dest=ROOT / "attempt-03-records"
    dest.mkdir()
    for path in ROOT.iterdir():
        if path.is_file() and path.suffix in (".json",".sha256",".md",".log"):
            shutil.copyfile(path,dest/path.name)
    for name in ("runtime-command.json","window.py","launch_runtime.py","request_case.py","analyse_attempt.py"):
        shutil.copyfile(HERE/name,dest/name)
    pins={str(p):sha(p) for p in (HERE / "runtime-site").rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    (HERE / "attempt").rename(dest/"attempt")
    save(ROOT / "attempt04-setup.json",dict(status="ARCHIVED_NOT_CONFIGURED",previous_attempt=str(dest),attention_sha256=pins))
    print("ATTEMPT03_ARCHIVED_J40_HEALTHY")


def configure():
    idle()
    setup=json.loads((ROOT / "attempt04-setup.json").read_text())
    assert setup["status"]=="ARCHIVED_NOT_CONFIGURED"
    for path,digest in setup["attention_sha256"].items(): assert sha(path)==digest
    validation=json.loads((ROOT / "harness-validation.json").read_text())
    assert validation["passed"] and not validation["torch_imported"]
    for path,digest in validation["source_sha256"].items(): assert sha(path)==digest
    from request_case import audit_server
    audit=audit_server("http://gitea.invalid")
    save(ROOT / "public-api-preflight.json",audit)
    version_tree=ast.parse((HERE / "runtime/vllm/_version.py").read_text())
    version=next(node.value.value for node in version_tree.body if isinstance(node,ast.Assign)
        and any(isinstance(target,ast.Name) and target.id=="__version__" for target in node.targets))
    source_paths=["renderers/online_renderer.py","renderers/base.py","v1/engine/input_processor.py",
        "v1/request.py","v1/core/kv_cache_utils.py","v1/core/kv_cache_manager.py","v1/metrics/loggers.py","_version.py"]
    save(ROOT / "cache-semantics.json",dict(effective_frozen_runtime_version=version,
        source_sha256={name:sha(HERE/"runtime/vllm"/name) for name in source_paths},
        propagation="CompletionRequest -> OnlineRenderer.prompt_extras -> engine_input -> EngineCoreRequest.cache_salt -> Request.cache_salt",
        hashing="Salt included in first block extra keys; each later block hashes its parent hash. Actual functions executed in CPU regression test.",
        counters="KVCacheManager records request.num_tokens and actual num_hits; Prometheus logger increments public prefix_cache_queries/hits counters.",
        proof_policy="Fresh TP4 PIDs per measurement; initial counters zero; same warmup in distinct salt; query counter must advance and hit/external-hit/preemption deltas must be zero. No cold claim from salt presence alone.",
        development_endpoints_enabled=False))
    private,nonce=ipc_safety.create_private()
    command=json.loads((HERE / "runtime-command.json").read_text())
    command["env"].update({key:str(private) for key in ("TMPDIR","TMP","TEMP","VLLM_RPC_BASE_PATH")})
    command["env"].update(J46_IPC_NONCE=nonce,KP_A2A_KEY="j46-cold-process-04")
    assert command["env"].get("VLLM_SERVER_DEV_MODE","0")=="0"
    save(HERE / "runtime-command.json",command)
    save(ROOT / "attempt04-ipc-preflight.json",ipc_safety.preflight(command))
    plan=dict(cells=[dict(name=f"{tag}-{mode}",case=tag,tokens=size,profile=mode=="profile",steps=steps)
        for size,tag,steps in ((32768,"prefill32k",[40,41]),(131072,"prefill131k",[220,221]))
        for mode in ("reference","profile")],warmup_tokens=8192,warmups_per_fresh_process=1,
        cache_salts={tag:dict(warmup=uuid4().hex+uuid4().hex,measurement=uuid4().hex+uuid4().hex)
                     for tag in ("prefill32k","prefill131k")},fresh_process_per_measurement=True,
        production_runtime_settings_unchanged=True,development_apis_enabled=False)
    save(HERE / "measurement-plan.json",plan)
    save(ROOT / "MAINTENANCE-AUTHORISED.json",dict(authorised_by_user=True,scope="J46_DIAGNOSTIC_ONLY",
        user_instruction_reference="Latest user2026-11-17T22:34:32Z resumes interrupted J46 fresh-process implementation; authorises ONE bounded profiling execution after checks, temporary J40 interruption, independent automatic restoration; original19:56 fresh-process/cache audit scope retained; no prior attempt04 launched",
        window_start_utc="2026-11-17T22:34:32+00:00",window_end_utc="2026-11-18T00:45:00+00:00",
        attempts_authorised=1,attempt="fresh-process-04",maximum_profile_runtime_seconds=2100,
        maximum_cleanup_seconds=90,maximum_independent_recovery_seconds=1800))
    old=[Path(line.split(None,1)[1].strip()) for line in (ROOT / "J46-INSTRUMENTATION.sha256").read_text().splitlines()]
    files=sorted(set(old+[HERE/name for name in ("fresh_process.py","test_harness.py","prepare_attempt04.py","measurement-plan.json")]))
    (ROOT / "J46-INSTRUMENTATION.sha256").write_text("".join(f"{sha(p)}  {p}\n" for p in files))
    setup.update(status="CONFIGURED_NOT_STARTED",api_preflight=audit,plan=plan,
                 private_directory=str(private),harness_tests=validation["tests"])
    save(ROOT / "attempt04-setup.json",setup)
    print(json.dumps(dict(status=setup["status"],fresh_process_cells=len(plan["cells"]),api_preflight=True,ipc=str(private))))


if __name__=="__main__":
    {"archive":archive,"configure":configure}[sys.argv[1]]()
